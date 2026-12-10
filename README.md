# Sales Copilot

Sales Copilot is a local-first sales assistant for asking questions about CRM opportunities, contacts, emails, and meetings. It provides a Flask chat application and a command-line interface, backed by local SQLite, ChromaDB, and a NetworkX knowledge graph.

> **Prototype security notice:** On first setup, each sample user's ID is also their initial web password. Passwords are hashed locally, but there is no password-change or user-administration flow. The Flask development server is bound to localhost. This prototype is not a production authentication or authorization boundary; do not expose it to a network or use real customer data.

## What it does

- Ingests CRM CSV, email JSONL, and meeting JSON files from `data/raw/`.
- Incrementally updates the local SQL, vector, and graph stores when files are added, changed, or deleted.
- Detects changed source files using a local manifest and refreshes the web app's stores at startup and when raw files change.
- Backfills structured-memory entries for existing indexed files on the first refresh after upgrading to this memory pipeline.
- Retrieves structured CRM facts, semantically relevant communications, and entity relationships; scopes results to the selected user's allowed accounts.
- Routes questions to structured, unstructured, or hybrid retrieval and uses a read-only, account-scoped text-to-SQL fallback for questions without a matching canned query.
- Applies prompt-injection and PII checks to input, verifies account access, and checks generated answers for unsupported claims, dates/amounts, and unsupported external actions.
- Extracts source-grounded facts, decisions, action items, and sentiment from emails and meetings into structured, account-scoped memory.
- Keeps core ingestion running if the optional extraction model returns invalid output; the refresh reports a warning and leaves those memory sources eligible for retry.
- Keeps an append-only version history for extracted claims and source-attributed relationships. Conflicting active values are surfaced as alternatives; authorized users can inspect history and resolve a conflict.
- Generates schema-validated answers with `answer`, `status`, and `follow_up_question` fields, while keeping the customer-facing answer as readable text.
- Produces customer-ready answers. When explicitly asked for advice, it can offer clearly framed suggestions based on relevant evidence and general business knowledge.
- Provides a terminal query/chat interface and a Flask web app with persistent, user-isolated conversations, chat history, and Markdown-formatted answers.
- Uses recent-turn summaries only when a question explicitly refers to prior context; independent questions use their own query and retrieved evidence.
- Uses escaped XML sections to distinguish memory, evidence, and the current question; restricts text-to-SQL to read-only, allowlisted, account-scoped queries.
- Provides CLI commands to inspect and resolve versioned memory conflicts, view store status, refresh data, and clear all web chat history.

## Architecture

This is a **modular monolith**, not a microservice deployment. The web app, query pipeline, and local stores share data and run as one local application. Splitting them into network services would add deployment and operational complexity without a demonstrated scaling or isolation benefit. Code is organized by responsibility so a service can be extracted later if a concrete need arises.

```text
main.py                 CLI entry point
web_app.py              Flask development-server entry point
config.py               Canonical paths, application settings, providers, and model roles
settings.py              Compatibility re-export of config.py
llm_config.py            Compatibility re-export of config.py model settings
schemas.py              Shared data contracts
src/
  web/                  Login, chat persistence, and raw-data auto-refresh
  pipelines/             Query and data-refresh orchestration
  ingestion/             Raw-file loading, cleaning, chunking, and entity extraction
  query/                 Guardrails, routing, retrieval, prompt assembly, and ranking
  inference/             Answer generation, conversation memory, and output checks
  storage/               SQLite, ChromaDB, entity resolution, and graph persistence
  llm/                   Provider client and retry handling
  utils/                 Shared logging
templates/               Flask login and chat pages
static/                  Chat JavaScript and CSS
data/raw/                Sample input data; replace or extend with supported files
data/store/              Generated local indexes, chat database, and credentials
scripts/                 Developer data-validation utilities
tests/                   Unit tests and optional provider-backed integration tests
requirements.txt         Runtime dependencies
requirements-dev.txt     Test dependencies plus runtime dependencies
```

The root-level entry points and configuration files are intentional: they keep the documented commands simple and are imported by both CLI and web paths. The `src/` packages already separate the system's main responsibilities, so moving files solely to create a different tree would add churn without improving those boundaries.

## Requirements

- Python 3.10 or newer (Python 3.11 is a good default).
- Git to clone the repository.
- A provider API key for the providers selected in `config.py`. The default configuration uses Groq for chat/query tasks and Gemini for structured insight extraction.
- Internet access for the configured cloud providers and the first local embedding-model download. The embedding model runs locally after download.

Provider model IDs and availability change. Check the provider's current documentation before selecting a model.

## Install

Clone the GitHub repository and enter the directory containing `main.py`:

```shell
git clone <repository-url>
cd <repository-directory>
```

If downloading a ZIP, extract it and open a terminal in the extracted project directory.

### Windows PowerShell

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
$env:GROQ_API_KEY = "<your Groq API key>"
$env:GEMINI_API_KEY = "<your Gemini API key>"
```

If PowerShell blocks activation, allow it for the current terminal only:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
export GROQ_API_KEY="<your Groq API key>"
export GEMINI_API_KEY="<your Gemini API key>"
```

The default model configuration uses Groq for query routing, answer generation, answer grounding, and conversation summaries; optional entity extraction also uses Groq. Enabled structured insight extraction uses Gemini. Set both keys for all default features. If you do not have a Gemini key, either set `ENABLE_INSIGHT_EXTRACTION = False` or switch the `insight_extractor` role to a provider for which you have a key. Keys must be available in the same terminal that starts the app. **Never put real API keys in source files or commit them.**

## Configure models and runtime settings

Edit [`config.py`](./config.py) for all non-secret configuration: paths, retrieval limits, token budgets, extraction options, server settings, embedding model, providers, and model roles. `settings.py` and `llm_config.py` remain compatibility modules; edit `config.py` rather than those shims. Keep provider keys and the Flask secret in environment variables.

`MODELS` maps independent tasks to provider/model pairs. Change a role's `provider` and `model` to select another model for that task; roles do not need to use the same provider. The providers available by default are `groq`, `openrouter`, and `gemini`, configured in `PROVIDERS`.

The `insight_extractor` requests JSON output and validates the returned structure and source evidence before storing it. Strict JSON Schema mode can be enabled per role with `supports_json_schema: True` for models that reliably support it; a provider schema-validation error falls back to JSON-object mode when available.

| Model role | Used for |
|---|---|
| `intent_classifier` | Chooses structured, unstructured, or hybrid query routing |
| `entity_extractor` | Finds explicitly mentioned people, companies, and opportunities in ingested text when LLM extraction is enabled |
| `insight_extractor` | Extracts source-grounded facts, decisions, actions, and sentiment during refresh |
| `answer_llm` | Writes schema-validated final answers and generates read-only text-to-SQL queries |
| `guardrail_llm` | Checks whether answer claims are supported by retrieved context |
| `conversation_summarizer` | Summarizes recent chat turns and filters memory for follow-up questions |

To switch a model for a particular purpose, edit only that role's `provider` and `model` in `MODELS`. For example, switch answer generation to OpenRouter:

```python
"answer_llm": {
    "provider": "openrouter",
    "model": "<provider/model-id>",
},
```

The same approach applies to other roles. For example, to move insight extraction to OpenRouter, change the `insight_extractor` entry instead. Keep the rest of the model-role entries unchanged if they should continue using their current providers. Then set `OPENROUTER_API_KEY` in the terminal before starting the app. For the built-in providers, the key names are `GROQ_API_KEY`, `OPENROUTER_API_KEY`, and `GEMINI_API_KEY`.

The app sends chat requests through an OpenAI-compatible chat-completions API. Ollama is **not registered by default**, but can be added to `PROVIDERS` for a local Ollama server:

```python
PROVIDERS["ollama"] = {
    "base_url": "http://localhost:11434/v1",
}
```

Then set the desired role's provider to `"ollama"` and its model to the locally installed model name. A provider without an `api_key_env` entry does not require a cloud key. Other OpenAI-compatible endpoints can be registered in the same way. The application retries transient failures against the configured model; it does not automatically fail over to another model.

Embeddings are configured in `EMBEDDING` and run locally using Sentence Transformers. If you change the embedding model, rebuild the index with `python main.py refresh --full`; old vectors may not be compatible with the new model.

Frequently changed runtime options are grouped near the top of `config.py`:

- `ANSWER_MAX_TOKENS`, `ANSWER_RETRY_MAX_TOKENS`, and `ANSWER_SCHEMA_RETRIES` control answer output limits and schema repair attempts.
- `PROMPT_TOKEN_BUDGET`, `TOP_K_VECTOR`, `MEMORY_INSIGHT_MAX_RESULTS`, and `MEMORY_INSIGHT_SCAN_LIMIT` control context size.
- `CHAT_DB_PATH` controls where persistent web conversations and messages are stored.
- `ENABLE_INSIGHT_EXTRACTION`, `INSIGHT_EXTRACTION_BATCH_SIZE`, `INSIGHT_EXTRACTION_MAX_CHARS_PER_RECORD`, and the extraction token settings control structured extraction. Extraction uses the `insight_extractor` model role and runs when source files are new or changed.
- `USE_LLM_EXTRACTION` separately controls LLM-assisted entity extraction.
- Paths, server host/port, input limits, guardrails, and retry/time-out settings are also in this file. Provider credentials remain environment variables and are intentionally not stored there.

Final query results expose a validated `structured_response` object with `answer`, `status` (`answered`, `insufficient_information`, or `blocked`), and `follow_up_question`. A web-level processing failure uses the same fields with status `error`. The existing `answer` field remains the customer-ready text.

## Run from the terminal

The first CLI query/chat needs initialized stores. Build them with:

```shell
python main.py refresh
```

Useful commands:

```shell
python main.py status
python main.py query "Why did the Figma opportunity fail?" --user alice
python main.py query "List all Closed Lost opportunities this quarter" --user carol --debug
python main.py chat
python main.py chat --user alice
python main.py wipe-chat-history
python main.py wipe-chat-history --yes
python main.py refresh
python main.py refresh --full
python main.py memory list --user alice
python main.py memory conflicts --user alice
python main.py memory history --user alice --key <memory_key>
python main.py memory resolve --user alice --key <memory_key> --entry <entry_id> --note "Confirmed by account owner"
```

`status` reports the last refresh and any raw-file changes. `refresh` processes additions, edits, and deletions. `refresh --full` rebuilds all generated stores and can take longer. The interactive CLI chat asks you to select a user unless `--user` is provided. Use `:exit` to end that user's chat and return to selection, `:quit` to exit, and `:debug` to toggle diagnostics.

The CLI's `--user` argument is a selector, not authentication. Only use it with data the selected user is permitted to see.

The `memory list` and `memory conflicts` outputs contain account-scoped claims and keys. Use a key with `memory history` to inspect superseded and retracted versions, or use one candidate ID from `memory conflicts` with `memory resolve`. The resolver rejects candidates outside the selected user's account scope. A resolution is applied to the knowledge graph immediately. Full refreshes preserve this version history.

`wipe-chat-history` asks for confirmation, then removes all saved web conversations and messages for every user. Use `--yes` to skip the prompt in a scripted run. It does not remove structured sales memory, raw data, search indexes, or saved credentials.

Opportunity IDs use the `OPP-` prefix.

## Run the web app

Start the app from the project directory:

```shell
python web_app.py
```

On startup, it checks the raw files and refreshes the stores before accepting requests. While running, the web app polls ingestible files under `data/raw/` every second and refreshes after they have settled. Changes made while the server was stopped are picked up at startup. `users.json` is read directly and does not require an index refresh. The CLI does not run a background watcher; use `python main.py refresh` for CLI workflows.

Open `http://127.0.0.1:5000` and sign in with a configured user ID. User IDs are read from `data/raw/users.json`; the login treats the ID case-insensitively. On the first app startup, the app creates a salted PBKDF2 hash for each configured user's initial password, which is the same string as that user's ID (for example, `alice` / `alice`). The hash is stored in the ignored `data/store/web_credentials.json`; existing hashes are preserved on later starts. Adding a new user seeds that new user's initial password from their ID.

There is **no dedicated admin account, admin role, password-change page, or user-management UI**. Account access is controlled by `allowed_account_ids`, not by the display `role`. In the included sample data, `carol` has role `manager` and `allowed_account_ids: ["*"]`, so Carol can query all accounts. The default password for this sample user is `carol`. Other demo users are limited to the account IDs listed for them in `users.json`.

Each user's conversations are stored separately and can be reopened from the sidebar. Separate browser sessions can use the app concurrently. To reset demo passwords, stop the app and delete only `data/store/web_credentials.json`; the next startup recreates all configured demo credentials with their user IDs as initial passwords. This resets every user's credential and is not a production password-reset mechanism.

The app uses Flask's development server and is intended for local use only. Do not deploy it publicly or use it with real customer data.

## Data and access

Raw input files go under `data/raw/`:

| Path | Format | Main fields |
|---|---|---|
| `crm/accounts.csv` | CSV | `account_id`, `name`, `domain`, `industry`, `owner_user_id` |
| `crm/contacts.csv` | CSV | `contact_id`, `account_id`, `full_name`, `email`, `title` |
| `crm/opportunities.csv` | CSV | `opportunity_id`, `account_id`, `name`, `amount`, `stage`, `close_date`, `owner_user_id` |
| `crm/opportunity_history.csv` | CSV | `history_id`, `opportunity_id`, `field`, `old_value`, `new_value`, `changed_at` |
| `emails/emails.jsonl` | One JSON object per line | `email_id`, `body`, `subject`, `from`, `to`, `cc`, `sent_at` |
| `meetings/*.json` | JSON object or list | `meeting_id`, `title`, `start_time`, `attendees`, `summary`, and transcript data |
| `users.json` | JSON list or `{"users": [...]}` | `user_id`, `name`, `role`, `allowed_account_ids` |

`allowed_account_ids` controls the account scope; `"*"` allows all accounts in this local prototype. The account scope is applied to retrieval and memory operations. The `role` field is descriptive and does not independently grant administrator privileges. Adding or changing records in supported source files is picked up on refresh. New queryable fields may require changes to the loader, SQLite schema/upsert logic, and text-to-SQL schema.

The included synthetic dataset contains 15 accounts, 30 contacts, 30 opportunities, 70 opportunity-history events, 75 emails, 25 meetings, and 15 users. Email addresses use the reserved `.example` domain. Account and opportunity scenarios are fictional, even where an organization name resembles a real company. Run `python main.py status` to see all configured user IDs.

## Tests

Install development dependencies:

```shell
python -m pip install -r requirements-dev.txt
```

Run the regular tests (no API key required):

```shell
python -m pytest -q
```

Provider-backed end-to-end query tests are opt-in and make real provider calls:

```powershell
$env:RUN_LLM_INTEGRATION_TESTS = "1"
python -m pytest -q tests\test_queries.py
```

```bash
export RUN_LLM_INTEGRATION_TESTS=1
python -m pytest -q tests/test_queries.py
```

They may consume provider quota. Configure provider credentials and refresh the sample stores first.

## Data handling and security

- SQLite, ChromaDB, the graph, and refresh manifest are stored under `data/store/`, which is ignored by Git. Chat histories, salted demo credential hashes, and the generated Flask session secret are also stored there.
- When a cloud chat provider is configured, user questions, retrieved CRM/email/meeting context, and chat history used for summarization are sent to that provider. Use only data approved for the selected provider. For local-only inference, register and configure a local OpenAI-compatible model provider; this is not configured by default.
- Web passwords are demo-only and initially equal the user ID; the CLI has no authentication. Account scoping is enforced in the application, but neither interface is a production authorization boundary.
- Text-to-SQL is limited to read-only SQLite access, allowlisted tables, account-filtered views, a query time limit, and a row limit. This does not replace a security review.
- The project does not include a license file. Ask the repository owner about reuse and redistribution rights.

## Troubleshooting

- **Store is empty or records are missing:** run `python main.py status`; use `python main.py refresh` for CLI or check the web app startup and auto-refresh logs.
- **Raw directory not found:** confirm the files are under `data/raw/` in the project directory.
- **Missing API key:** confirm the role's provider in `config.py` and set its key in the same terminal that starts the app.
- **Provider 401/403/404:** verify the key, model ID, and provider access in the provider console.
- **Hugging Face unauthenticated warning:** the embedding model can download anonymously; a token may improve download rate limits.
- **Web login:** use a configured user ID as both the sample username and initial password.
