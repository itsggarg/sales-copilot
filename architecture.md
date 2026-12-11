# Sales Copilot architecture

This document describes the implemented system: its runtime components, data stores, request flows, knowledge-graph visualization, security boundaries, and user-interface wireframes. For installation and day-to-day operation, see [HowToUse.md](HowToUse.md). For the full configuration reference, see [README.md](README.md).

## 1. Architectural overview

Sales Copilot is a **local-first modular monolith**. The CLI and Flask web application share the same ingestion, retrieval, answer-generation, and guardrail pipelines. Business data is read from local files rather than a live CRM. Structured records, semantic indexes, graph data, chat history, and credentials remain on the local machine; configured language-model providers receive masked prompts and retrieved evidence when a query or extraction requires them.

```text
                           +------------------------------+
                           |            USERS             |
                           +---------------+--------------+
                                           |
                              +------------+------------+
                              |                         |
                              v                         v
                    +-----------------+       +----------------------+
                    |   Terminal UI   |       |    Flask web UI      |
                    |    main.py      |       | web_app.py + browser |
                    +--------+--------+       +-----------+----------+
                             |                            |
                             +-------------+--------------+
                                           |
                                           v
                            +---------------------------+
                            |   Application pipelines   |
                            |                           |
                            |  refresh_pipeline.py      |
                            |  query_pipeline.py        |
                            +------------+--------------+
                                         |
              +--------------------------+--------------------------+
              |                          |                          |
              v                          v                          v
    +-------------------+    +--------------------+    +---------------------+
    |    Ingestion      |    | Query + inference  |    |    Web services     |
    | load/clean/chunk  |    | route/retrieve/    |    | auth/sessions/chat  |
    | extract/resolve   |    | answer/guardrails  |    | graph API/watcher   |
    +---------+---------+    +---------+----------+    +----------+----------+
              |                        |                          |
              v                        v                          v
    +-------------------+    +--------------------+    +---------------------+
    |   Local storage   |    |   LLM adapters     |    | Browser rendering   |
    | SQLite            |    | chat + decisions   |    | HTML/CSS/Canvas     |
    | ChromaDB          |    | local embeddings   |    | polling every 5 sec |
    | NetworkX / JSON   |    +---------+----------+    +---------------------+
    | chat SQLite       |              |
    +-------------------+              v
                             +--------------------+
                             | Groq / OpenRouter  |
                             | optional Gemini or |
                             | compatible endpoint|
                             +--------------------+
```

### Main design properties

- **One shared answer path:** terminal and web questions both call `query_pipeline.answer_query()`.
- **Multiple indexes, one ontology:** SQLite, ChromaDB, and NetworkX represent different views of the same resolved sales records.
- **Account scope at every layer:** user input, SQL, vector search, graph retrieval, memory, generated output, and graph visualization all apply `allowed_account_ids`.
- **Local deterministic controls:** authorization, text-to-SQL restrictions, amount/date checks, schema validation, and relation traversal do not depend solely on an LLM.
- **Read-only business behavior:** the application does not update a CRM, send email, schedule meetings, or perform other external actions.
- **Prototype deployment:** the bundled Flask development server is intended for loopback use, not public or production deployment.

## 2. Source-tree responsibilities

| Path | Responsibility |
|---|---|
| `main.py` | CLI refresh, status, one-shot query, interactive chat, memory administration, and chat-history deletion |
| `web_app.py` | Web startup, background raw-data refresh, embedding warmup, and Flask development server |
| `config.py` | Canonical paths, feature flags, model roles, providers, limits, and validation |
| `settings.py`, `llm_config.py` | Compatibility re-exports of canonical configuration |
| `schemas.py` | Shared dataclass contracts for records, entities, plans, retrieved context, answers, and users |
| `src/ingestion/` | Raw loading, normalization, PII masking, deduplication, chunking, entity extraction, insight extraction, and change detection |
| `src/storage/` | SQLite, ChromaDB, entity resolution, knowledge graph, versioned memory, and text-to-SQL enforcement |
| `src/query/` | Domain/input checks, entity-aware intent routing, multi-store retrieval, ranking, context budgets, and prompt construction |
| `src/inference/` | Structured answer generation, follow-up summaries, and output guardrails |
| `src/llm/` | OpenAI-compatible HTTP client, retry behavior, local embeddings, and Decisions API client |
| `src/pipelines/` | End-to-end refresh and query orchestration |
| `src/web/` | Authentication, routes, session/CSRF enforcement, chat persistence, graph endpoint, and raw-file watcher |
| `templates/` | Login and chat/graph HTML |
| `static/chat.js` | AJAX chat behavior and safe message rendering |
| `static/knowledge-graph.js` | Live graph polling, canvas layout, search/filtering, pan/zoom/drag, and node details |
| `static/chat.css` | Responsive chat and graph-dialog styling |
| `tests/` | Offline unit tests and explicitly enabled provider-backed integration tests |

## 3. Runtime processes and concurrency

Starting `python web_app.py` creates one Flask application and two daemon workers:

```text
Main process
|
+-- Flask threaded development server
|   +-- GET /login, GET /
|   +-- POST /chat                  synchronous query pipeline
|   +-- GET /api/knowledge-graph    scoped graph JSON + ETag
|   +-- chat/account/session routes
|
+-- raw-data-auto-refresh thread
|   +-- inspect source files every 1 second
|   +-- debounce changes for 1.5 seconds
|   +-- run refresh; retry failures after 5 seconds
|
+-- embedder-warmup thread
    +-- load the configured Sentence Transformer in background
```

The initial refresh does not block web startup. Questions can report that the store is not ready until ingestion finishes. SQLite chat access uses WAL, foreign keys, and a busy timeout for concurrent local requests. Graph persistence uses a temporary file followed by atomic replacement. A running process checks the graph file signature and reloads changed data.

The CLI does not start the watcher or warmup workers. Run `python main.py refresh` explicitly when using only the CLI.

## 4. Ingestion and refresh architecture

### 4.1 Input formats

```text
data/raw/
|
+-- crm/accounts.csv
+-- crm/contacts.csv
+-- crm/opportunities.csv
+-- crm/opportunity_history.csv
+-- emails/emails.jsonl
+-- meetings/*.json
+-- users.json                    access scopes; read directly at runtime
```

`users.json` controls identity and account scope but is not indexed as customer content. All included companies and people are synthetic sample data.

### 4.2 Refresh sequence

`src/pipelines/refresh_pipeline.py` coordinates refresh:

```text
              NEW / MODIFIED / DELETED SOURCE FILES
                             |
                             v
                  SHA-256 change detection
                             |
                             v
             Build the complete current input world
             in memory before destructive writes
                             |
              +--------------+--------------+
              |                             |
              v                             v
      Load and normalize             Extract and resolve
      records and metadata           entities and relations
              |                             |
              +--------------+--------------+
                             |
                             v
                Validate linking and records
                             |
          +------------------+-------------------+
          |                  |                   |
          v                  v                   v
   SQLite upserts      Chunk + embed         Build graph
   CRM + comm meta     email/meeting text    resolved ontology
   source tracking     into ChromaDB         NetworkX -> JSON
   versioned memory          |                   |
          |                  |                   |
          +------------------+-------------------+
                             |
                             v
                Atomically write manifest last
```

Incremental refresh reconstructs the complete entity/link world because a changed CRM record can affect resolution of an older communication. It rewrites changed files and records whose links changed, removes deleted source data, retries pending memory extraction, and saves the manifest only after successful index updates.

A full refresh clears generated business/vector/graph stores but preserves versioned-memory history and human conflict resolutions. Malformed input is detected before existing valid stores are wiped.

### 4.3 Structured memory

Emails and meetings can produce facts, decisions, action items, relationships, and sentiment. Each extracted claim includes evidence and source identity. Memory entries have `current`, `superseded`, or `retracted` status. Competing current values remain visible as conflicts rather than being silently collapsed. CLI memory resolution writes a resolution and rebuilds graph relationships.

## 5. Query and answer architecture

Both interfaces execute the same logical sequence:

```text
User question
     |
     v
Load user and allowed account IDs
     |
     v
Check store readiness
     |
     v
+----------------------------------------------------------+
| INPUT GUARDRAILS                                         |
| PII mask -> System-1 + regex injection checks            |
| -> sales/ontology relevance -> deterministic account auth |
+----------------------------------------------------------+
     |
     v
Build QueryPlan
(entity IDs, account/opportunity scope, dates, route, SQL hint)
     |
     v
+---------------- MULTI-STORE RETRIEVAL -------------------+
| Structured: scoped SQL / restricted text-to-SQL           |
| Semantic: scoped ChromaDB vector search                   |
| Ontology: relevant graph neighborhood facts               |
| Memory: current claims, alternatives, and conflicts       |
+----------------------------------------------------------+
     |
     v
Rank, time-decay, deduplicate, group conflicts, trim to budget
     |
     v
Build escaped evidence prompt
     |
     v
Provider-backed structured answer generation
{ answer, status, follow_up_question }
     |
     v
+----------------------------------------------------------+
| OUTPUT GUARDRAILS                                        |
| relevance + account access + action limitation + PII      |
| amount/date evidence + optional grounding + citation      |
| validation + unsupported-sentence warn/remove behavior    |
+----------------------------------------------------------+
     |
     v
AnswerResult -> terminal output or persisted web message
```

### 5.1 Intent routes

- **Structured:** stages, amounts, owners, counts, dates, lists, and opportunity history.
- **Unstructured:** objections, concerns, email content, meeting transcripts, and summaries.
- **Hybrid:** explanations requiring CRM fields and communication evidence.

Provider routing failures or invalid labels fall back to hybrid retrieval. Restricted plans always retain account filters even when no entity was recognized.

### 5.2 Text-to-SQL boundary

Generated SQL is limited to one `SELECT` or `WITH ... SELECT`. Execution uses account-filtered temporary views, bind parameters, an allowlist, a read-only connection, SQLite authorizer checks, a progress-handler deadline, and a row limit. Empty account scope does not invoke the model.

### 5.3 Conversation continuity

Recent messages are stored per user and conversation. A summary is requested only for an explicit follow-up. Summaries provide continuity, not factual evidence; amount/date and grounding checks use currently retrieved sources instead of earlier assistant statements.

## 6. Knowledge-graph architecture

### 6.1 Data model

The graph is a directed `networkx.MultiDiGraph`, persisted as `data/store/graph.json`. Relation type is the edge key, so the same pair of entities can have multiple semantic relationships.

```text
              +-------------+
              |   Account   |
              |   ACC-...   |
              +------+------+
                     ^
          works_at   |   belongs_to
                     |
        +------------+-------------+
        |                          |
+-------+--------+        +--------+---------+
|    Contact     |        |   Opportunity    |
| CON/EXT/INT... |<-------|     OPP-...      |
+-------+--------+ has_contact +----------------+
        ^                          ^
        | sent_by / sent_to        | about
        | attended_by              |
+-------+--------+        +--------+---------+
|     Email      |        |     Meeting      |
|     EM-...     |        |      MT-...      |
+----------------+        +------------------+

Email and Meeting can also be "about" an Account.
```

Node payloads contain `id`, `type`, `name`, `aliases`, and `attributes`. Important types are account, opportunity, contact, email, and meeting. External and internal participants use `EXT:` and `INT:` IDs. Internal users are not expanded during normal graph traversal, preventing a shared employee from bridging unrelated account scopes.

### 6.2 Scoped graph HTTP API

`GET /api/knowledge-graph` requires the same valid Flask session as chat. The route calls `knowledge_graph.get_visualization()` with the current user's `allowed_account_ids`.

For restricted users, traversal starts only at allowed account nodes and expands two hops. It does not cross another account, a node explicitly owned by a denied account, or an internal user. Contacts are leaves rather than expansion bridges. Emails and meetings must resolve through `account_id`, `opportunity_id`, `about`, `belongs_to`, or `works_at` ownership evidence to an allowed account/opportunity; a shared participant alone does not make a communication visible.

Only edges whose two endpoints survive this filter are returned. Node details use a server-side per-type attribute allowlist. Cross-record bookkeeping such as `seen_in`, source metadata, merge history, and resolver internals is not serialized. `['*']` returns the complete graph topology with the same display-safe attributes; an empty scope returns an empty graph.

Responses are private, revalidatable, and varied by cookie. The response version is a SHA-256 hash of the complete scoped payload, and the ETag combines that hash with user identity. A permission change or a graph replacement therefore cannot revalidate an older cached graph with different content. Missing or invalid sessions receive a JSON `401` with a login URL instead of an HTML redirect that the poller could mistake for graph data.

Example response shape:

```json
{
  "nodes": [
    {
      "id": "ACC-001",
      "type": "account",
      "name": "Figma Inc.",
      "aliases": [],
      "attributes": {"domain": "figma.example"}
    }
  ],
  "edges": [
    {"source": "OPP-001", "target": "ACC-001", "relation": "belongs_to"}
  ],
  "built_at": "2026-12-11T12:39:34+05:30",
  "version": "sha256-of-scoped-response",
  "account_count": 1
}
```

### 6.3 Live browser visualization

```text
Raw file changes
      |
      v
RawDataAutoRefresher -> refresh_pipeline -> atomic graph.json replacement
                                                  |
Browser (dialog open)                             |
      |                                           |
      +-- GET /api/knowledge-graph every 5 sec ---+
      |       If-None-Match / ETag revalidation
      v
Scoped JSON nodes + edges
      |
      v
Clustered radial layout in static/knowledge-graph.js
      |
      v
HTML Canvas + DOM search/filter/details controls
```

Polling runs only while the dialog is open. Returning to a visible browser tab triggers an immediate refresh; closing the dialog cancels the outstanding request and timer. Unchanged ETags avoid rebuilding the layout. Existing node positions are preserved across graph updates. Manual refresh is also available. This is near-real-time file-backed updates, not a WebSocket stream or a live CRM connection.

The frontend uses no external graph library or CDN. Canvas provides scalable rendering; regular DOM controls provide search, filters, details, and keyboard-operable actions. Node and relationship values are inserted with `textContent`, not executable HTML.

## 7. Web UI wireframes

### 7.1 Sign-in

```text
+--------------------------------------------------------------+
|                                                              |
|                         +------------------+                 |
|                         | [S]              |                 |
|                         | PRIVATE WORKSPACE|                 |
|                         | Welcome back     |                 |
|                         | Sign in to ...   |                 |
|                         |                  |                 |
|                         | User ID          |                 |
|                         | [______________] |                 |
|                         | Password         |                 |
|                         | [______________] |                 |
|                         | [   Sign in    ] |                 |
|                         +------------------+                 |
+--------------------------------------------------------------+
```

### 7.2 Chat page and bottom-left graph launcher

```text
+----------------------+-------------------------------------------------------+
| [S] Sales Copilot    | PRIVATE WORKSPACE              [green] Alice Morgan  |
|                      | Conversation title                                   |
| [ + New chat ]       +-------------------------------------------------------+
|                      |                                                       |
| YOUR CONVERSATIONS   |                Conversation messages                  |
|  Figma opportunity   |                                                       |
|  Allied renewal      |   [A] Alice                                           |
|                      |       What happened with Figma?                       |
|                      |   [S] Sales Copilot                                   |
|                      |       Grounded Markdown answer...                     |
|                      |                                                       |
|                      |                                                       |
|                      |   +---------------------------------------------+     |
| [graph] Knowledge    |   | Ask a question about your sales data... [^] |     |
|         graph        |   +---------------------------------------------+     |
|                      |       Your conversation is saved privately...           |
+----------------------+-------------------------------------------------------+
  ^
  +-- fixed launcher at the bottom-left, above the user/sign-out area
```

### 7.3 Interactive graph dialog

```text
+--------------------------------------------------------------------------------+
| YOUR ACCOUNT-SCOPED ONTOLOGY                 [green Live 10:42:18]       [x] |
| Live knowledge graph                                                           |
+--------------------------------------------------------------------------------+
| [Search accounts, people, opportunities...] [x]Types...        [Refresh]       |
|        [x] Accounts [x] Opportunities [x] Contacts [x] Emails [x] Meetings    |
+-------------------------------------------------------+------------------------+
|                                                       | Selected node            |
|                   (Contact)                           | [account]                |
|                       \                               | Figma Inc.               |
|                        \                              | ACC-001                  |
|      (Email)-----------(ACCOUNT)-----------(Meeting)  |                          |
|                       /   \                           | domain: figma.example    |
|                      /     \                          | industry: Design Software|
|          (Opportunity)     (Contact)                  |                          |
|                                                       | Direct relationships (4) |
|   Drag=pan  Drag node=move  Wheel=zoom      [+]       | -> has_contact ...       |
|                                             [-]       | <- about ...             |
|                                             [fit]     |                          |
+-------------------------------------------------------+------------------------+
| 14 of 14 nodes - 24 relationships        Updates automatically every 5 seconds |
+--------------------------------------------------------------------------------+
```

### 7.4 Narrow-screen layout

```text
+------+--------------------------------------+
| [S]  | Conversation title          [Alice]  |
| [+]  |--------------------------------------|
|      |                                      |
|      |          Chat messages               |
|      |                                      |
| [gr] |                                      |
|      |  [ Message composer............ [^] ]|
| [A]  |                                      |
+------+--------------------------------------+

Graph dialog on a narrow screen:

+--------------------------------------+
| Live knowledge graph  [Live]    [x]  |
| [Search................] [Refresh]   |
| [scrollable node-type filters......] |
+--------------------------------------+
|                                      |
|          Interactive canvas          |
|                                  [+] |
|                                  [-] |
|                              [fit]   |
+--------------------------------------+
| Scrollable selected-node details     |
+--------------------------------------+
| 14 of 14 nodes - 24 relationships    |
+--------------------------------------+
```

## 8. Persistence and consistency

| Store | Contents | Important behavior |
|---|---|---|
| `data/store/sales.db` | CRM, communication metadata, source tracking, versioned memory, resolutions | Account-scoped reads; read-only restricted text-to-SQL |
| `data/store/chroma/` | Communication embeddings and metadata | Account/opportunity/time filters; local embedding model |
| `data/store/graph.json` | Nodes, typed edges, aliases, attributes, ID map | Atomic writes; hot reload on signature change |
| `data/store/manifest.json` | File hashes and refresh timestamps | Written last after refresh |
| `data/store/web_chat.sqlite3` | CLI/web conversations and messages | User + conversation scoping; WAL and busy timeout |
| `data/store/web_credentials.json` | Salted PBKDF2-SHA256 password hashes | 600,000 iterations; existing strong credentials preserved |
| `data/store/web_session_secret` | Generated Flask session secret when not configured | Persistent local browser-session signing |

Deleting the whole store is not routine troubleshooting: it can remove chat history, credentials, and memory resolutions as well as generated indexes.

## 9. Web request and browser-security controls

- Login, chat, new-chat, and logout mutations require CSRF tokens.
- Every non-login/non-static route requires a configured user in the browser session.
- Conversation reads include both user ID and conversation ID.
- Session cookies default to `HttpOnly` and `SameSite=Lax`; `Secure` is configurable for HTTPS.
- Message size and request-body size are bounded.
- User messages are inserted as text. Assistant Markdown is rendered with raw HTML and images disabled.
- Graph properties, search values, and relationship labels are rendered as text rather than HTML.
- The graph API applies account scope on the server; hiding nodes in the browser is not the security control.
- Passwords are never derived from user IDs. Generated credentials are salted hashes.

These controls do not make Flask's development server a production identity or multi-tenant security boundary.

## 10. External services and deployment boundaries

Default external calls go to Groq for chat tasks and OpenRouter for structured extraction/System-1 decisions. Gemini or another OpenAI-compatible endpoint can be configured per task. The local embedding model is downloaded initially and then runs locally. There is no automatic cross-provider failover.

Cloud providers can receive masked questions, retrieved evidence, source records, summaries, and answers. Local embeddings therefore do not make the whole application offline. Pattern-based PII masking is not comprehensive sensitive-data discovery, and grounding checks cannot guarantee correctness.

The architecture is optimized for a local prototype-scale dataset. It has no job queue, token streaming, production WSGI configuration, managed identity service, live CRM connector, or external-action executor.
