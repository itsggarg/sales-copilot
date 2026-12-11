# Sales Copilot

Sales Copilot is a local-first, ontology-aware sales question-answering application. It combines CRM records, customer emails, meeting transcripts, a knowledge graph, vector search, and versioned structured memory to answer questions through either a terminal interface or a Flask web application.

The application is a **modular monolith**. SQLite, ChromaDB, the NetworkX graph, chat history, credentials, and generated indexes remain on the local machine. By default, language-model and System‑1 decision requests use cloud providers; embeddings run locally after the initial model download.

**Documentation:** [End-user guide](HowToUse.md) · [Detailed architecture and ASCII wireframes](architecture.md)

> **Security and scope notice**
>
> This repository is a local prototype, not a production identity or multi-tenant security boundary. The web server uses Flask's development server and binds to `127.0.0.1` by default. Do not expose it publicly, use it with unapproved customer data, or treat the CLI's `--user` option as authentication. The assistant answers sales-workspace questions only; it does not send email, schedule meetings, modify CRM records, or perform other external actions.

## Table of contents

1. [Implemented functionality](#implemented-functionality)
2. [Architecture and request flow](#architecture-and-request-flow)
3. [Requirements](#requirements)
4. [Complete installation guide](#complete-installation-guide)
5. [Configuration and secrets](#configuration-and-secrets)
6. [Choosing and switching models](#choosing-and-switching-models)
7. [Using the terminal interface](#using-the-terminal-interface)
8. [Using the web application](#using-the-web-application)
9. [Web user IDs, passwords, and account access](#web-user-ids-passwords-and-account-access)
10. [Input data and custom datasets](#input-data-and-custom-datasets)
11. [Refresh and structured-memory behavior](#refresh-and-structured-memory-behavior)
12. [Guardrails and answer validation](#guardrails-and-answer-validation)
13. [Generated files and local storage](#generated-files-and-local-storage)
14. [Runtime configuration reference](#runtime-configuration-reference)
15. [Testing and validation](#testing-and-validation)
16. [Troubleshooting](#troubleshooting)
17. [Project layout](#project-layout)
18. [Operational limitations](#operational-limitations)

---

## Implemented functionality

### Data ingestion and ontology construction

- Loads the supplied CRM CSV files, email JSONL records, and meeting JSON files from `data/raw/`.
- Normalizes dates, email addresses, domains, strings, nested participant metadata, subjects, titles, summaries, and transcript turns.
- Removes email noise and masks configured phone, SSN, and payment-card patterns in unstructured content and metadata.
- Deduplicates cleaned records and splits email/meeting content into timestamped, source-attributed chunks.
- Extracts accounts, contacts, opportunities, communications, and relationships using deterministic extraction, with optional LLM-assisted entity extraction.
- Resolves entities, aliases, external participants, and account/opportunity links into a persisted NetworkX knowledge graph.
- Recognizes entity names, aliases, `ACC-`/`CON-`/`OPP-` IDs, and account domains during ontology-aware guardrail checks.
- Reloads `graph.json` when another process refreshes it, so a running web process does not keep a stale ontology.

### Incremental refresh and local indexes

- Detects new, modified, and deleted source files using SHA-256 hashes in `data/store/manifest.json`.
- Supports incremental refresh and full rebuilds.
- Validates and constructs the complete input world before wiping or deleting existing store data. A malformed source file therefore does not destroy the last working index.
- Writes structured records to SQLite, semantic chunks to ChromaDB, and entities/relationships to `graph.json`.
- Retries failed structured-memory extraction on every later refresh, including refreshes with unrelated raw-file changes.
- Automatically watches raw files while the web app is running. Initial refresh and embedding-model warmup run in background threads so they do not block web startup.

### Retrieval and answer generation

- Routes each question to one of three retrieval strategies:
  - **Structured:** CRM fields, stages, amounts, owners, counts, lists, dates, and opportunity history.
  - **Unstructured:** email content, meeting transcripts, objections, concerns, and summaries.
  - **Hybrid:** questions requiring both CRM facts and communications.
- Uses account-scoped SQL filters for common opportunity queries.
- Uses read-only, account-scoped text-to-SQL when a structured question does not have a complete canned implementation.
- Uses local Sentence Transformer embeddings for vector search, with batched encoding, bounded caching, and background model warmup.
- Applies time decay, near-duplicate removal, source ranking, and prompt-token budgeting.
- Combines SQL rows, vector passages, graph facts, and relevant structured-memory claims.
- Uses recent conversation summaries only for explicit follow-ups and only as continuity—not as factual evidence.
- Produces schema-validated responses with `answer`, `status`, and `follow_up_question` fields.
- Supports clearly framed sales recommendations when explicitly requested, while keeping account-specific claims grounded in evidence.
- Removes internal source citations and instructs the model to omit record IDs from normal customer-facing answers unless the user specifically asks for IDs.

### Structured memory and conflict resolution

- Extracts source-grounded facts, decisions, action items, relationships, and sentiment from emails and meetings in bounded batches.
- Validates model output and evidence before storing extracted claims.
- Keeps versioned memory with `current`, `superseded`, and `retracted` states.
- Surfaces conflicting active values as alternatives instead of silently selecting one.
- Supports account-scoped CLI commands to list claims, inspect conflicts, view history, and resolve a conflict.
- Rebuilds the knowledge graph after a memory resolution.
- Preserves memory history and resolutions during full refreshes.

### Input and output guardrails

- Masks configured PII patterns before provider-backed System‑1 checks and before chat persistence.
- Detects prompt injection using regular expressions and a System‑1 decision model.
- Rejects off-topic requests such as “Build me a calculator” before routing or answer generation.
- Rejects off-topic generated output as a second line of defense.
- Enforces account scope at input, retrieval, memory, and output stages.
- Detects denied account references by name, explicit ID, opportunity ID, contact ID, and domain.
- Batches output System‑1 checks for access violations, unsupported external actions, and answer support into one decision request.
- Checks amounts and dates deterministically against retrieved evidence.
- Optionally performs a separate LLM grounding check for unsupported claims.
- Prevents the assistant from claiming it performed external actions.
- Supports warning or removal modes for unsupported answer sentences.

### Terminal and web experiences

- Single-question CLI queries with optional diagnostics.
- Interactive CLI chat with persistent per-user history across restarts.
- Flask login with CSRF protection, isolated browser sessions, and per-user conversations.
- Persistent sidebar conversation history, new-chat creation, Markdown-formatted answers, and responsive chat behavior.
- A bottom-left **Knowledge graph** button opens an interactive, account-scoped canvas with search, node-type filters, node details, drag/pan/zoom controls, and automatic updates every five seconds while open.
- Bounded recent-turn retrieval and page rendering for long conversations.
- A shared `wipe-chat-history` command for deleting both CLI and web conversations.

---

## Architecture and request flow

See [architecture.md](architecture.md) for the detailed component model, persistence design, security boundaries, graph-visualization flow, and ASCII wireframes.

### Components

| Component | Responsibility |
|---|---|
| `main.py` | CLI commands for refresh, status, query, chat, memory administration, and history deletion |
| `web_app.py` | Web entry point, background refresh, and embedding warmup |
| `config.py` | Canonical paths, feature switches, providers, models, limits, and validation |
| `settings.py` / `llm_config.py` | Compatibility re-exports; edit `config.py`, not these shims |
| `schemas.py` | Shared dataclass contracts for records, plans, contexts, answers, users, and guardrails |
| `src/ingestion/` | Loading, cleaning, deduplication, chunking, entity extraction, insight extraction, and change detection |
| `src/storage/` | SQLite, ChromaDB, knowledge graph, entity resolution, memory, and text-to-SQL enforcement |
| `src/query/` | Domain/input guardrails, intent routing, retrieval, prompt building, ranking, and synthesis |
| `src/inference/` | Answer generation, conversation summaries, and output guardrails |
| `src/llm/` | OpenAI-compatible chat client, retries, embeddings, and Decisions API client |
| `src/pipelines/` | End-to-end refresh and query orchestration |
| `src/web/` | Authentication, Flask routes, chat persistence, scoped knowledge-graph API, and raw-file watching |

### Refresh flow

```text
Raw CSV / JSONL / JSON
        │
        ▼
Hash and load all source files
        │
        ▼
Normalize + clean + mask + deduplicate
        │
        ▼
Extract and resolve entities and relationships
        │
        ├──► SQLite: CRM, communication metadata, versioned memory
        ├──► ChromaDB: embedded email/meeting chunks
        └──► graph.json: sales ontology and relationships
        │
        ▼
Atomically update manifest
```

### Query flow

```text
CLI or web message
        │
        ▼
PII masking → injection checks → ontology relevance → account authorization
        │
        ▼
Intent routing and account-scoped query plan
        │
        ├──► SQL / scoped text-to-SQL
        ├──► ChromaDB vector search
        ├──► Knowledge-graph facts
        └──► Structured memory and conflicts
        │
        ▼
Rank, deduplicate, and trim context
        │
        ▼
Schema-validated answer generation
        │
        ▼
Output relevance + access + PII + action + evidence guardrails
        │
        ▼
Customer-facing answer and structured response
```

---

## Requirements

- **Python 3.10 or newer.** Python 3.11 is recommended for a conservative installation; the project is also tested in the current development environment with Python 3.13.
- **Git**, if cloning rather than downloading a ZIP.
- Enough disk space for Python dependencies, the local embedding model, and generated ChromaDB indexes.
- Internet access for:
  - downloading Python packages;
  - the first embedding-model download;
  - configured cloud chat providers;
  - the OpenRouter Decisions API.
- Provider accounts and API keys for the default configuration:
  - `GROQ_API_KEY`
  - `OPENROUTER_API_KEY`
- `GEMINI_API_KEY` is only needed if a model role is switched to Gemini.

Provider model IDs, free-tier availability, quotas, and capabilities change over time. Confirm a selected model in the provider's current documentation.

---

## Complete installation guide

### 1. Download the project

```bash
git clone <repository-url>
cd <repository-directory>
```

Replace `<repository-url>` with the repository's Git URL. If using a ZIP download, extract it and open a terminal in the directory containing `main.py` and `config.py`.

### 2. Create and activate a virtual environment

A virtual environment prevents project dependencies from changing the system Python installation.

#### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

If the `py` launcher is unavailable, use:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation for the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

#### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

### 3. Install runtime dependencies

With the virtual environment activated:

```bash
python -m pip install -r requirements.txt
```

The main packages include Flask, ChromaDB, Sentence Transformers, NetworkX, RapidFuzz, Requests, and `python-dotenv`.

### 4. Create the local environment file

#### Windows PowerShell

```powershell
Copy-Item .env.example .env
```

#### macOS or Linux

```bash
cp .env.example .env
```

Edit `.env` and replace every placeholder needed by the selected configuration:

```dotenv
GROQ_API_KEY=your-real-groq-key
OPENROUTER_API_KEY=your-real-openrouter-key
FLASK_SECRET_KEY=your-long-random-session-secret
WEB_BOOTSTRAP_PASSWORD=your-local-password-at-least-12-characters
```

Important behavior:

- `.env` is loaded automatically from the project root.
- Environment variables already set in the terminal take precedence over `.env`.
- `.env` is ignored by Git. `.env.example` is intentionally tracked and contains no real secrets.
- Never commit API keys, passwords, session secrets, generated credentials, or `data/store/` contents.
- `FLASK_SECRET_KEY` is optional for local use; the app generates and persists a random key in `data/store/web_session_secret` if omitted.
- `WEB_BOOTSTRAP_PASSWORD` is optional. If omitted, the app generates a different random password for each newly provisioned user and prints it to the startup log. Setting it explicitly is usually easier for a local demo.

To use environment variables only in the current terminal instead of `.env`:

#### Windows PowerShell

```powershell
$env:GROQ_API_KEY = "<your Groq key>"
$env:OPENROUTER_API_KEY = "<your OpenRouter key>"
$env:FLASK_SECRET_KEY = "<a long random value>"
$env:WEB_BOOTSTRAP_PASSWORD = "<a local password of at least 12 characters>"
```

#### macOS or Linux

```bash
export GROQ_API_KEY="<your Groq key>"
export OPENROUTER_API_KEY="<your OpenRouter key>"
export FLASK_SECRET_KEY="<a long random value>"
export WEB_BOOTSTRAP_PASSWORD="<a local password of at least 12 characters>"
```

### 5. Build the initial stores

```bash
python main.py refresh
```

On a fresh clone this performs a full build of the SQLite, ChromaDB, graph, memory, and manifest stores. The first run can take longer because it:

1. downloads the local embedding model;
2. embeds the supplied communications;
3. performs batched structured-insight extraction when enabled;
4. builds the ontology and versioned memory.

Check the result:

```bash
python main.py status
```

### 6. Verify a terminal query

```bash
python main.py query "Why did the Figma opportunity fail?" --user alice
```

For unrestricted sample access:

```bash
python main.py query "List all Closed Lost opportunities this quarter" --user carol
```

### 7. Start either interface

Terminal chat:

```bash
python main.py chat --user alice
```

Web application:

```bash
python web_app.py
```

Open <http://127.0.0.1:5000> and sign in using a user ID from `data/raw/users.json` and the bootstrap password described in [Web user IDs, passwords, and account access](#web-user-ids-passwords-and-account-access).

---

## Configuration and secrets

### Canonical configuration

Edit **`config.py`** for non-secret configuration. It contains:

- paths and generated-store locations;
- retrieval and prompt limits;
- text-to-SQL controls;
- extraction feature switches and batch sizes;
- output-guardrail behavior;
- model providers and task roles;
- local embedding selection;
- retry and timeout settings;
- chat-history limits;
- web host, port, cookie, and input limits;
- System‑1 decision model and thresholds.

`settings.py` and `llm_config.py` are compatibility re-exports. Do not maintain competing settings in those files.

### Secret configuration

| Variable | Purpose | Default requirement |
|---|---|---|
| `GROQ_API_KEY` | Default chat, answer, routing, grounding, summary, and optional entity models | Required by default |
| `OPENROUTER_API_KEY` | Default insight extraction and System‑1 Decisions API | Required by default |
| `GEMINI_API_KEY` | Any role switched to the Gemini provider | Only when Gemini is used by an enabled role |
| `FLASK_SECRET_KEY` | Signs Flask browser sessions | Optional; a persistent random local key is generated if absent |
| `WEB_BOOTSTRAP_PASSWORD` | Initial password for newly created or rotated local web credentials | Optional; random per-user passwords are generated if absent |

Disabled optional model roles do not require their provider keys. For example, `entity_extractor` is not key-validated while `USE_LLM_EXTRACTION=false`, and `insight_extractor` is not key-validated while `ENABLE_INSIGHT_EXTRACTION=false`.

---

## Choosing and switching models

### Default task-model mapping

The `MODELS` dictionary in `config.py` assigns a provider and model independently to each task.

| Role | Default provider and model | Used for |
|---|---|---|
| `intent_classifier` | Groq / `openai/gpt-oss-20b` | Structured, unstructured, or hybrid routing |
| `entity_extractor` | Groq / `qwen/qwen3.8-27b` | Optional LLM-assisted entity extraction during ingestion |
| `insight_extractor` | OpenRouter / `meta/muse-ember-1.1:free` | Source-grounded facts, decisions, actions, relationships, and sentiment |
| `answer_llm` | Groq / `openai/gpt-oss-120b` | Final answers and text-to-SQL generation |
| `guardrail_llm` | Groq / `openai/gpt-oss-20b` | Optional unsupported-claim grounding check |
| `conversation_summarizer` | Groq / `openai/gpt-oss-20b` | Follow-up summaries and memory filtering |

Two model systems are configured separately:

1. **Chat-task models** in `MODELS`, using OpenAI-compatible chat-completions endpoints.
2. **System‑1 decisions** using `DECISIONS_MODEL` and the OpenRouter Decisions API. The default is `perplexity/pplx-decider-v1.3:free`.

The local embedding model is configured independently in `EMBEDDING`.

### Switch one task to another provider

Edit only the relevant role. For example, to move answer generation to OpenRouter:

```python
MODELS["answer_llm"] = {
    "provider": "openrouter",
    "model": "<openrouter-model-id>",
}
```

Set `OPENROUTER_API_KEY`, then restart the CLI or web process. Other roles continue using their existing models.

To move structured insight extraction to Groq:

```python
MODELS["insight_extractor"] = {
    "provider": "groq",
    "model": "<groq-model-id>",
}
```

To use Gemini:

```python
MODELS["conversation_summarizer"] = {
    "provider": "gemini",
    "model": "<gemini-model-id>",
}
```

The Gemini provider uses Google's OpenAI-compatible endpoint at `https://generativelanguage.googleapis.com/v1beta/openai`. Set `GEMINI_API_KEY` for any enabled Gemini role.

### JSON capability flags

Providers and roles can declare:

```python
"supports_json_mode": True
"supports_json_schema": True
```

- `supports_json_mode` enables OpenAI-compatible JSON-object responses.
- `supports_json_schema` enables strict JSON Schema responses where supported.
- Strict-schema rejection can fall back to JSON-object mode when available.
- Answer, insight, and memory outputs are still validated in application code; provider flags do not replace local validation.

Only enable a capability that the selected provider and model actually support.

### Use Ollama or another OpenAI-compatible endpoint

Ollama is not registered by default. Add a provider in `config.py`:

```python
PROVIDERS["ollama"] = {
    "base_url": "http://localhost:11434/v1",
}

MODELS["answer_llm"] = {
    "provider": "ollama",
    "model": "<locally-installed-model-name>",
}
```

A provider without `api_key_env` does not require a cloud API key. Other OpenAI-compatible local or hosted endpoints can be registered in the same way, with an `api_key_env` entry when authentication is required.

The client retries transient failures against the configured model. It does **not** automatically fail over to another provider.

### Change the System‑1 decision model

Set these environment variables when the replacement supports the OpenRouter Decisions API:

```dotenv
DECISIONS_MODEL=<decision-capable-model-id>
DECISIONS_API_URL=https://openrouter.ai/api/alpha/decisions
DECISIONS_API_KEY_ENV=OPENROUTER_API_KEY
```

`DECISIONS_API_KEY_ENV` names the environment variable containing the key; it is not the key itself.

Decision thresholds are configurable separately for injection, unsupported claims, external actions, and access violations. `DECISION_PIL_THRESHOLD` remains a backward-compatible alias for `DECISION_INJECTION_THRESHOLD`.

### Change the embedding model

Edit:

```python
EMBEDDING = {
    "model": "sentence-transformers/all-MiniLM-L6-v2",
}
```

Or set `EMBEDDING_MODEL`. After changing embeddings, rebuild all vectors:

```bash
python main.py refresh --full
```

Do not mix vectors produced by incompatible embedding models. Embedding caches are keyed by model name, and repeated query texts reuse cached vectors.

---

## Using the terminal interface

Run all commands from the project root with the virtual environment activated.

### Refresh and status

```bash
python main.py refresh
python main.py refresh --full
python main.py status
```

- `refresh` processes new, modified, and deleted files, stale relationships, and pending memory extraction.
- `refresh --full` rebuilds generated SQL/vector/graph stores from the raw data and preserves versioned memory history and resolutions.
- `status` reports the last refresh, pending source changes, store readiness, and configured user IDs.

### Ask one question

```bash
python main.py query "What is the amount of the Figma opportunity?" --user alice
python main.py query "What objections did John raise?" --user alice
python main.py query "Show all opportunities" --user carol
python main.py query "Why did the opportunity fail?" --user carol --debug
```

`query` defaults to `--user alice` when omitted. `--debug` adds the query plan, retrieved context, prompt, draft answer, guardrail flags, sources, and stage timings to terminal output. Debug output can contain sensitive retrieved data and should not be shared casually.

### Interactive terminal chat

```bash
python main.py chat
python main.py chat --user alice
python main.py chat --user carol --debug
```

Without `--user`, the app displays a user-selection menu. Chat commands include:

| Command | Behavior |
|---|---|
| `:help` | Show interactive help |
| `:debug` | Toggle diagnostics for the current chat |
| `:exit` | End the current user's chat and return to user selection |
| `:quit` | Exit the application |
| `:switch` / `:user` | Reminds you to use `:exit` before switching users |

CLI history is stored per user in the shared chat SQLite database and resumed on restart. `CHAT_SUMMARY_TURNS` controls how many recent exchanges are available for follow-up summaries.

**The CLI's `--user` option is only a data-scope selector. It does not authenticate the person at the terminal.**

### Inspect and resolve structured memory

```bash
python main.py memory list --user alice
python main.py memory list --user alice --limit 50
python main.py memory conflicts --user alice
python main.py memory history --user alice --key <memory_key>
python main.py memory resolve --user alice --key <memory_key> --entry <entry_id> --note "Confirmed by account owner"
```

- `memory list` shows current account-scoped claims and memory keys.
- `memory conflicts` shows unresolved alternatives and candidate entry IDs.
- `memory history` shows current, superseded, and retracted versions visible in the user's scope.
- `memory resolve` selects a supported candidate, validates account scope, and rebuilds the graph.

### Delete saved chat history

```bash
python main.py wipe-chat-history
python main.py wipe-chat-history --yes
```

The first command asks for confirmation; `--yes` skips the prompt. This deletes **all CLI and web conversations for every user**. It does not delete raw data, sales indexes, structured memory, credentials, or the session secret.

---

## Using the web application

### Start the server

```bash
python web_app.py
```

Default address: <http://127.0.0.1:5000>.

At startup the app:

1. validates configuration;
2. creates or validates local credentials;
3. initializes the chat store;
4. starts raw-file refresh in a background thread;
5. warms the local embedding model in another background thread;
6. starts Flask's development server.

Until initial indexing completes, queries can return a store-not-ready response. The server then polls ingestible files under `data/raw/`, waits for changes to settle, and refreshes automatically. CLI-only workflows do not run this watcher; use `python main.py refresh`.

### Web functionality

- Sign-in and sign-out.
- CSRF-protected POST forms, including login, chat, new chat, and logout.
- Per-user conversation lists and isolated message history.
- New conversations from the sidebar.
- Markdown-formatted assistant answers with HTML disabled and images disabled.
- Safe rendering of user text.
- Persistent sessions using a configured or generated Flask secret.
- Bounded rendering of the latest messages, controlled by `CHAT_PAGE_MESSAGE_LIMIT`.
- Account-scoped retrieval and output checks identical to the CLI pipeline.
- A live knowledge-graph dialog with no external frontend or CDN dependency.

### Interactive knowledge graph

Select **Knowledge graph** at the bottom left of the chat page. The dialog displays accounts, opportunities, contacts, emails, meetings, and their typed relationships for the signed-in user's allowed account scope.

- Click a node for properties and direct relationships; click a listed relationship to follow it.
- Drag nodes to reposition them, drag empty space to pan, and use the wheel or buttons to zoom.
- Search by name, alias, or ID; press Enter to center the first match.
- Toggle node types with the filter checkboxes and use the fit button to reset the viewport.
- Use **Refresh** for an immediate update, or leave the dialog open for automatic five-second checks.
- Press Escape, click outside the dialog, or use the close button to return to chat.

The browser calls authenticated `GET /api/knowledge-graph` only while the dialog is open. Responses use private caching, user-and-scoped-content ETags, and cookie variation. On the server, restricted graph traversal cannot cross denied accounts, explicitly denied account-owned nodes, contacts, or internal-user nodes; communications require allowed ownership evidence, and node attributes use a display-safe allowlist. The graph reloads after the existing raw-file watcher (or a CLI refresh) replaces `data/store/graph.json`. This is near-real-time file-backed polling, not a WebSocket or live CRM connection.

See the [knowledge-graph user guide](HowToUse.md#3-explore-the-live-knowledge-graph) and [graph architecture](architecture.md#6-knowledge-graph-architecture) for details.

### Server settings

```dotenv
SERVER_HOST=127.0.0.1
PORT=5000
FLASK_COOKIE_SECURE=false
```

Keep `SERVER_HOST=127.0.0.1` for local use. `FLASK_COOKIE_SECURE=true` is appropriate only when serving over HTTPS. Changing the host to a non-loopback address is not a production deployment strategy; use a proper WSGI server, HTTPS, managed identities, secret management, and a security review instead.

---

## Web user IDs, passwords, and account access

### How user IDs work

- Users are defined in `data/raw/users.json`.
- The web login accepts a configured `user_id` case-insensitively.
- There is no self-service registration or user-management page.
- The `name` field is display text.
- The `role` field is descriptive; it does not grant permissions by itself.
- `allowed_account_ids` is the actual data-scope rule.
- `"*"` in `allowed_account_ids` grants access to every account.
- Account access is enforced during input authorization, SQL/vector/graph/memory retrieval, memory administration, and output access checks.

Example user:

```json
{
  "user_id": "alice",
  "name": "Alice Morgan",
  "role": "rep",
  "allowed_account_ids": ["ACC-001", "ACC-002"]
}
```

### How passwords are provisioned

On web startup, the app ensures that every configured user has a credential in `data/store/web_credentials.json`.

- If `WEB_BOOTSTRAP_PASSWORD` is set, newly provisioned users receive that password. It must contain at least 12 characters.
- If it is not set, each newly provisioned user receives a different cryptographically random password, printed to the local startup log.
- Passwords are **never derived from the user ID**.
- Legacy credentials whose password equaled the user ID are detected and rotated automatically.
- Credentials are stored as salted PBKDF2-SHA256 hashes with 600,000 iterations, not plaintext passwords.
- Existing non-predictable credential hashes are preserved on later startups.
- Changing `WEB_BOOTSTRAP_PASSWORD` does **not** change an existing preserved credential.

For a simple local demo, setting one bootstrap password means every sample user initially uses that same password with their own user ID. This is convenient for local evaluation, not a production credential model.

### Reset local passwords

There is no password-change or per-user administration UI. To reprovision every local web credential:

1. Stop the web app.
2. Set the desired `WEB_BOOTSTRAP_PASSWORD`, or leave it unset for random passwords.
3. Delete only `data/store/web_credentials.json`.
4. Restart `python web_app.py`.
5. Use the configured bootstrap password or the random passwords printed in the log.

This does not delete chat history or sales data. Do not delete the whole store merely to reset a password.

### Who has access to all accounts?

**Carol Bennett — user ID `carol` — has access to all accounts** in the supplied sample data:

```json
{
  "user_id": "carol",
  "name": "Carol Bennett",
  "role": "manager",
  "allowed_account_ids": ["*"]
}
```

Carol's wildcard scope, not the `manager` label, grants all-account access. There is no separate administrator account.

### Original sample users

The original 15 users are listed below. The expanded dataset also includes 85 additional users in `data/raw/users.json`, with representative and manager roles scoped to 1, 2, 3, or 6 accounts. None of the additional users has wildcard access; `carol` remains the all-account sample user.

| User ID | Display name | Role | Allowed account IDs |
|---|---|---|---|
| `alice` | Alice Morgan | rep | `ACC-001`, `ACC-002` |
| `bob` | Bob Chen | rep | `ACC-003` |
| `carol` | Carol Bennett | manager | **All accounts (`*`)** |
| `maya` | Maya Patel | rep | `ACC-004` |
| `devin` | Devin Brooks | rep | `ACC-005` |
| `nia` | Nia Foster | rep | `ACC-006` |
| `luis` | Luis Romero | rep | `ACC-007` |
| `ava` | Ava Kim | rep | `ACC-008` |
| `ethan` | Ethan Ross | rep | `ACC-009` |
| `priya` | Priya Shah | rep | `ACC-010` |
| `theo` | Theo Ward | rep | `ACC-011` |
| `zuri` | Zuri James | rep | `ACC-012` |
| `noah` | Noah Green | rep | `ACC-013` |
| `leila` | Leila Haddad | rep | `ACC-014` |
| `arjun` | Arjun Mehta | rep | `ACC-015` |

These identities and all included customer scenarios are synthetic.

---

## Input data and custom datasets

Place source files under `data/raw/` using the supported layouts.

| Path | Format | Principal fields |
|---|---|---|
| `crm/accounts.csv` | CSV | `account_id`, `name`, `domain`, `industry`, `owner_user_id`, `created_date` |
| `crm/contacts.csv` | CSV | `contact_id`, `account_id`, `full_name`, `email`, `title`, `is_primary`, `phone` |
| `crm/opportunities.csv` | CSV | `opportunity_id`, `account_id`, `primary_contact_id`, `name`, `amount`, `currency`, `stage`, dates, `owner_user_id`, `loss_reason` |
| `crm/opportunity_history.csv` | CSV | `history_id`, `opportunity_id`, `field`, `old_value`, `new_value`, `changed_at` |
| `emails/emails.jsonl` | One JSON object per line | `email_id`, `thread_id`, `subject`, `body`, `from`, `to`, `cc`, `sent_at` |
| `meetings/*.json` | JSON object or list | `meeting_id`, `title`, `start_time`, `end_time`, `attendees`, `summary`, transcript data |
| `users.json` | JSON list or `{"users": [...]}` | `user_id`, `name`, `email`, `role`, `allowed_account_ids` |

Meeting transcripts can be supplied as `transcript_turns`, `turns`, or `transcript`. Participants can include names and email addresses. Use stable unique record IDs and ISO dates/times where possible.

The included expanded dataset contains **100 accounts, 200 contacts, 50 opportunities, 152 opportunity-history events, 200 unique raw emails, 70 meetings, and 100 users**. The original CRM and user records are preserved. During consistency cleanup, the redundant second `EM-0002` row was replaced by the previously unused, unique `EM-0008` record, and summaries were added to `MT-0002` and `MT-0005` from their existing transcripts. The additional records cover varied industries, buying roles, sales stages, commercial values, implementation concerns, objections, and outcomes. Email addresses use reserved `.example` domains, phone numbers use fictional `555` ranges, and all people, companies, and sales scenarios are synthetic.

The additive generator is idempotent and can be checked with `python scripts/expand_sample_data.py`; when the expanded totals are already present it makes no changes. After refreshing the stores, `python scripts/validate_dataset.py` verifies raw and processed counts, unique IDs, references, chronology, participant identities, access scopes, graph contents, vector metadata, and manifest hashes.

Notes for custom data:

- Opportunity IDs conventionally use `OPP-`; account and contact IDs use `ACC-` and `CON-`.
- Unsupported CRM filenames or malformed meeting JSON cause refresh to fail safely before existing data is wiped. Correct the source and rerun refresh.
- `users.json` is read directly for login and account scope, so access changes do not require reindexing. If internal participant identities or domains used by ingestion change, refresh the data as well.
- Adding queryable fields may require coordinated loader, SQL schema/upsert, and text-to-SQL schema changes.
- Keep real credentials and unapproved customer data out of the repository.

---

## Refresh and structured-memory behavior

### Incremental refresh

Incremental refresh:

1. detects raw-file and pending-memory changes;
2. loads, cleans, extracts, resolves, and links the complete current dataset in memory;
3. only then deletes replaced/deleted records;
4. rewrites changed files and records whose entity links or relationships changed;
5. retries pending memory sources without unnecessarily duplicating unchanged vector chunks;
6. rebuilds graph facts and writes the manifest last.

### Full refresh

```bash
python main.py refresh --full
```

Full refresh validates the current raw input first, then rebuilds generated indexes. Use it after changing the embedding model or when generated stores are intentionally being reconstructed. Versioned memory history and human conflict resolutions are preserved.

### Extraction failure recovery

`ENABLE_INSIGHT_EXTRACTION=true` is the default. Records are processed in batches controlled by `INSIGHT_EXTRACTION_BATCH_SIZE` (default `8`). Failures can be split/retried according to configuration. If extraction still fails:

- core CRM/vector/graph ingestion can continue;
- refresh reports a warning;
- failed memory sources remain pending;
- every subsequent refresh retries them.

To disable model-generated insights while retaining deterministic entity/relationship ingestion:

```dotenv
ENABLE_INSIGHT_EXTRACTION=false
```

To enable optional LLM-assisted entity extraction:

```dotenv
USE_LLM_EXTRACTION=true
```

---

## Guardrails and answer validation

### Input sequence

The input pipeline performs these logically separate checks:

1. **PII masking:** masks configured phone, SSN, and card patterns before System‑1 or persistence.
2. **Prompt-injection screening:** combines a System‑1 decision with normalized regex checks.
3. **Ontology relevance:** requires sales-domain terminology, a contextual sales follow-up, or an ontology entity match.
4. **Authorization:** resolves mentioned accounts/opportunities/contacts and rejects denied or unverifiable access for restricted users.

An empty entity list does not bypass retrieval scoping: restricted plans always retain their allowed account filters.

### Output sequence

Output validation includes:

- PII masking before external checks;
- sales-domain relevance;
- one batched System‑1 request for access, external-action, and support judgments;
- deterministic account access using names, IDs, aliases, and domains;
- unsupported external-action detection;
- amount/date verification against retrieved evidence;
- optional LLM grounding;
- citation validation and customer-facing citation removal;
- warning or removal of unsupported sentences.

Conversation summaries are excluded from factual evidence used by amount/date and grounding checks. This prevents an earlier assistant mistake from becoming self-certifying evidence in a later turn.

### Hallucination filter modes

```dotenv
HALLUCINATION_FILTER_MODE=warn
```

- `warn`: appends `[unverified]` to flagged sentences.
- `remove`: removes flagged sentences and returns a not-verified message if nothing supportable remains.

### Text-to-SQL restrictions

Text-to-SQL is enabled by default and restricted to:

- one `SELECT` or `WITH ... SELECT` statement;
- allowlisted sales tables;
- temporary account-filtered views;
- bound parameters;
- SQLite authorizer checks;
- read-only connections;
- query time and row limits.

These controls reduce risk but do not replace a production security review.

---

## Generated files and local storage

`data/store/` is ignored by Git, except for `.gitkeep`.

| Path | Contents |
|---|---|
| `data/store/sales.db` | CRM tables, communication metadata, source files, versioned memory, and resolutions |
| `data/store/chroma/` | Embedded communication chunks and ChromaDB metadata |
| `data/store/graph.json` | Persisted sales ontology and relationships |
| `data/store/manifest.json` | Last refresh time, file hashes, and ingestion timestamps |
| `data/store/web_chat.sqlite3` | CLI and web conversations for all users, isolated by user ID |
| `data/store/web_credentials.json` | Salted local web-password hashes |
| `data/store/web_session_secret` | Generated Flask session secret when `FLASK_SECRET_KEY` is absent |

Back up `data/store/` only in accordance with the sensitivity of its contents. Deleting it forces reindexing and can remove chat history, credentials, and memory resolutions; do not delete it as a routine troubleshooting step.

---

## Runtime configuration reference

Common environment overrides are shown below. Additional limits and patterns are documented by their names in `config.py`.

| Setting | Default | Purpose |
|---|---:|---|
| `ENABLE_TEXT_TO_SQL` | `true` | Enables scoped text-to-SQL fallback |
| `ENABLE_INSIGHT_EXTRACTION` | `true` | Enables model-generated structured insights |
| `USE_LLM_EXTRACTION` | `false` | Enables optional LLM entity extraction |
| `ENABLE_GROUNDING_CHECK` | `true` | Enables the additional answer-grounding model call |
| `HALLUCINATION_FILTER_MODE` | `warn` | `warn` or `remove` unsupported sentences |
| `INSIGHT_EXTRACTION_BATCH_SIZE` | `8` | Records per insight-extraction request |
| `CHAT_SUMMARY_TURNS` | `5` | Recent exchanges available for follow-up summaries |
| `CHAT_PAGE_MESSAGE_LIMIT` | `200` | Maximum latest messages rendered on a web page |
| `MAX_CHAT_MESSAGE_CHARS` | `4000` | Maximum web message length |
| `MAX_HTTP_CONTENT_BYTES` | `65536` | Maximum Flask request-body size |
| `LLM_MAX_RETRIES` | `4` | Transient provider retry count |
| `LLM_TIMEOUT_SEC` | `60` | Provider request timeout |
| `LLM_EMBED_BATCH_SIZE` | `32` | Embedding encode batch size |
| `LLM_EMBED_CACHE_SIZE` | `1024` | Maximum cached text/model embeddings |
| `EMBEDDING_MODEL` | `sentence-transformers/all-MiniLM-L6-v2` | Local embedding model |
| `SERVER_HOST` | `127.0.0.1` | Flask bind address |
| `PORT` | `5000` | Flask port |
| `FLASK_COOKIE_SECURE` | `false` | Secure-cookie flag; use with HTTPS |
| `DECISION_INJECTION_THRESHOLD` | `0.5` | Injection probability threshold |
| `DECISION_UNSUPPORTED_CLAIM_THRESHOLD` | `0.5` | Flags when `P(supported)` is below this value |
| `DECISION_EXTERNAL_ACTION_THRESHOLD` | `0.5` | External-action probability threshold |
| `DECISION_ACCESS_VIOLATION_THRESHOLD` | `0.5` | Access-violation probability threshold |

Boolean environment values accept `1`, `true`, `yes`, or `on` as true. Model providers, model IDs, retrieval limits, PII regexes, and other structured settings are edited in `config.py`.

---

## Testing and validation

### Install development dependencies

```bash
python -m pip install -r requirements-dev.txt
```

This includes runtime dependencies plus `pytest`, Ruff, and Vulture.

### Run the regular suite

```bash
python -m pytest -q
```

The regular suite does not require live provider calls. Provider-backed integration tests are skipped unless explicitly enabled.

Useful additional checks:

```bash
python -m compileall -q main.py web_app.py config.py schemas.py src scripts tests
python -m ruff check main.py web_app.py config.py schemas.py settings.py llm_config.py src scripts tests --select F
python -m vulture main.py web_app.py config.py schemas.py src scripts --min-confidence 80
python scripts/verify_entity_links.py
python scripts/validate_dataset.py
git diff --check
```

The entity-link script uses the production load-and-clean path and validates account/opportunity resolution, independent participant-domain checks, and selected known sample relationships without making LLM calls. Run `validate_dataset.py` after a successful refresh for the broader raw-versus-processed integrity audit; it is read-only and exits nonzero with specific errors if the stores are stale or the data is inconsistent.

### Run provider-backed integration tests

Configure provider credentials and refresh the sample stores first. These tests make real provider requests and can consume quota.

#### Windows PowerShell

```powershell
$env:RUN_LLM_INTEGRATION_TESTS = "1"
python -m pytest -q tests\test_queries.py
```

#### macOS or Linux

```bash
export RUN_LLM_INTEGRATION_TESTS=1
python -m pytest -q tests/test_queries.py
```

Unset the opt-in variable afterward if you no longer want live tests to run.

---

## Troubleshooting

### Configuration validation reports a missing API key

Check the provider for each **enabled** role in `MODELS`, then set the corresponding key in `.env` or the terminal. The default configuration needs both Groq and OpenRouter. Disabled optional entity/insight extraction roles do not require keys.

### A provider returns 401, 403, or 404

- Verify the key and provider account.
- Confirm the model ID is currently available to that account.
- Confirm the endpoint is OpenAI-compatible.
- Check quota and provider-side model permissions.
- For System‑1 failures, verify `DECISIONS_MODEL`, `DECISIONS_API_URL`, and `DECISIONS_API_KEY_ENV` separately from chat models.

### Store is empty or incomplete

Run:

```bash
python main.py status
python main.py refresh
```

For the web app, inspect startup/background-refresh logs. Queries may report store-not-ready until the first refresh completes.

### A refresh reports malformed input

Correct the indicated CSV/JSON source and rerun refresh. Loading occurs before destructive writes, so the previous valid store is preserved when input parsing fails.

### Structured-memory extraction failed

Core ingestion can still complete. Inspect the warning and provider logs, fix the model/key/output issue, then run `python main.py refresh` again. Pending sources are retried even when other files also changed.

### “Build me a calculator” or another general request is refused

This is intentional. Sales Copilot is scoped to the sales workspace, its ontology, and sales follow-ups. It is not a general-purpose coding, trivia, or creative-writing assistant.

### Web login fails

- Use a configured user ID such as `alice`, `bob`, or `carol`.
- Use the current bootstrap password or the random password printed when that user's credential was created.
- Remember that changing `WEB_BOOTSTRAP_PASSWORD` does not change an existing credential.
- If intentionally resetting all local credentials, stop the app, delete only `data/store/web_credentials.json`, and restart.
- For all-account sample access, sign in as **`carol`**, not merely with any user whose role appears managerial.

### First query or first refresh is slow

The first embedding-model download/load and initial vector build can be slow. Web warmup and refresh run in background threads. Subsequent repeated embeddings use the bounded cache.

### Embedding model was changed and results look inconsistent

Run `python main.py refresh --full` to recreate all vectors with the new model.

### Browser session expired after a restart

Set a stable `FLASK_SECRET_KEY`. Without one, the app persists a generated key in `data/store/web_session_secret`; deleting that file invalidates existing sessions.

### Hugging Face warning or download failure

The default embedding model can normally download anonymously. Check network access and rate limits. A Hugging Face token may help in restricted environments, but it is not a substitute for the configured LLM provider keys.

---

## Project layout

```text
.
├── .env.example             Safe environment template; copy to .env
├── README.md                Feature, setup, configuration, and operations reference
├── HowToUse.md              End-user chat, graph, CLI, and troubleshooting guide
├── architecture.md          Detailed architecture and ASCII UI wireframes
├── config.py                Canonical application and model configuration
├── settings.py              Compatibility settings export
├── llm_config.py            Compatibility model export
├── schemas.py               Shared data contracts
├── main.py                  CLI entry point
├── web_app.py               Flask entry point and background warmup
├── requirements.txt         Runtime dependencies
├── requirements-dev.txt     Runtime plus test dependencies
├── data/
│   ├── raw/                 Synthetic CRM, emails, meetings, and users
│   └── store/               Generated local data; ignored by Git
├── scripts/
│   ├── verify_entity_links.py
│   ├── expand_sample_data.py  Additive, idempotent expanded sample-data generator
│   └── validate_dataset.py    Raw and processed consistency validation
├── src/
│   ├── ingestion/           Load, clean, chunk, extract, detect changes
│   ├── storage/             SQL, vectors, graph, memory, entity resolution
│   ├── query/               Relevance, input checks, routing, retrieval, prompts
│   ├── inference/           Answers, summaries, output guardrails
│   ├── llm/                 Chat/embeddings client and System‑1 decisions
│   ├── pipelines/           Query and refresh orchestration
│   ├── web/                 Auth, routes, chat store, auto-refresh
│   └── utils/               Shared logging
├── static/                  Chat/graph JavaScript and responsive CSS
├── templates/               Login, chat, and knowledge-graph dialog pages
└── tests/                   Unit and opt-in integration tests
```

---

## Operational limitations

- The application is optimized for a local prototype-scale dataset, not a distributed high-volume deployment.
- Chat requests perform synchronous provider calls and can take time under rate limits.
- There is no automatic model failover, job queue, production WSGI configuration, managed identity service, or per-user password-administration UI.
- Cloud providers can receive questions, retrieved context, and recent history after configured PII masking. Use only data approved for those providers. Local embeddings do not make the complete system offline.
- PII masking is pattern-based and does not identify every possible name, address, secret, or sensitive attribute.
- Grounding and guardrails reduce unsupported answers but cannot guarantee correctness.
- The assistant cannot execute external actions; recommendations and drafts are informational only.
- The project does not include a license file. Ask the repository owner about reuse and redistribution rights.
