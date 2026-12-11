# How to use Sales Copilot

Sales Copilot answers questions about the accounts, opportunities, contacts, emails, and meetings in your local sales workspace. You can use a browser chat or a terminal. The browser also includes an interactive, automatically updated knowledge graph.

> **Scope:** Sales Copilot reads the files in `data/raw/`; it is not connected to a live CRM. It cannot send email, schedule meetings, edit opportunities, or perform other external actions. The supplied people and companies are synthetic.

## 1. Set up the project

### Requirements

- Python 3.10 or newer; Python 3.11 is recommended.
- Internet access to install dependencies, download the embedding model initially, and call the configured model providers.
- Groq and OpenRouter API keys for the default configuration.

### Windows PowerShell

Open PowerShell in the project directory, then run:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

If `py` is unavailable, replace the first command with `python -m venv .venv`. If PowerShell blocks activation for this terminal, run:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

### macOS or Linux

Open a terminal in the project directory, then run:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env
```

### Add your local settings

Open the new `.env` file and replace the placeholders:

```dotenv
GROQ_API_KEY=your-real-groq-key
OPENROUTER_API_KEY=your-real-openrouter-key
FLASK_SECRET_KEY=your-long-random-session-secret
WEB_BOOTSTRAP_PASSWORD=your-local-password-at-least-12-characters
```

- The bootstrap password must contain at least 12 characters.
- If `WEB_BOOTSTRAP_PASSWORD` is omitted, the app prints a different generated password for each new web user at startup.
- If `FLASK_SECRET_KEY` is omitted, the app generates and saves a local session secret.
- Never commit `.env` or share real API keys.
- Existing passwords are preserved on later startups; changing the bootstrap value does not reset them.

### Build the local indexes

With the virtual environment activated, run:

```bash
python main.py refresh
python main.py status
```

The first refresh can take longer because it downloads the embedding model, indexes communications, extracts structured insights, and builds the graph. Use `python main.py refresh --full` after changing the embedding model or when you intentionally want to rebuild the generated indexes.

## 2. Use the browser chat

### Start and sign in

Run:

```bash
python web_app.py
```

Open <http://127.0.0.1:5000> and enter:

1. A **user ID** from `data/raw/users.json`, such as `alice`.
2. Your configured bootstrap password or the generated password printed in the startup log.

In the supplied sample data, `carol` can access all accounts. Other users see only their allowed accounts. The displayed role does not grant access; `allowed_account_ids` does.

Keep the terminal running while using the app. Stop the server with `Ctrl+C` when finished.

### Ask a question

Type a sales question in the composer and press **Send**. You can ask about:

- Opportunity stage, value, owner, close date, history, or loss reason.
- Accounts and their contacts.
- Concerns, objections, decisions, and action items in emails or meetings.
- Explanations that combine CRM information and communications.
- Comparisons and recommendations supported by retrieved evidence.

Examples:

```text
What is the amount of the Figma opportunity?
Why did the Figma opportunity fail?
What objections did John raise?
Summarize the latest meeting for Allied Corp.
List all Closed Lost opportunities this quarter.
```

Use follow-up wording such as “What meetings did we have with them?” when continuing the same topic. Start **New chat** for a separate conversation. Previous conversations appear in the left sidebar and are saved locally for the signed-in user.

Answers can be marked as unverified or refused when evidence is insufficient, a request is outside the sales workspace, or an account is outside your access scope. This is expected behavior.

## 3. Explore the live knowledge graph

Select **Knowledge graph** in the **bottom-left corner** of the chat page, above the user/sign-out area. On a narrow screen, use the small graph icon in the same area.

The graph shows only the signed-in user's permitted account network:

| Color | Node type | Examples |
|---|---|---|
| Purple | Account | A customer company |
| Green | Opportunity | A deal belonging to an account |
| Blue | Contact | CRM, external, or internal participant |
| Orange | Email | An indexed email |
| Pink | Meeting | An indexed meeting |

Lines are labeled relationships in the details panel, such as `works at`, `belongs to`, `has contact`, `about`, `sent by`, `sent to`, and `attended by`.

### Graph controls

- **Select a node:** click it to see its ID, properties, and direct relationships.
- **Follow a relationship:** select a relationship in the details panel to open the connected node.
- **Move a node:** drag it to a new position.
- **Pan:** drag empty space. With the canvas focused, arrow keys also pan.
- **Zoom:** use the mouse wheel, the `+`/`−` buttons, or `+`/`-` on a focused canvas.
- **Fit everything:** use the home/fit button, double-click empty space, or press `0` on the focused canvas.
- **Search:** enter a name, alias, or record ID. Matching nodes are highlighted. Press **Enter** to select and center the first match.
- **Filter:** use the node-type checkboxes to show or hide accounts, opportunities, contacts, emails, and meetings.
- **Center a node:** double-click it, or open it through search or a relationship.
- **Refresh now:** select **Refresh**.
- **Close:** select `×`, press **Escape**, or click outside the dialog.

While the dialog is open, the browser checks for graph changes every **5 seconds** and updates automatically after a refresh. Closing the dialog stops its polling. Node positions are preserved when unchanged data is revalidated or when new graph data arrives.

The graph reflects `data/store/graph.json`, not a live CRM. While `python web_app.py` is running, the app watches supported source files and refreshes after changes settle. You can also run `python main.py refresh` in another activated terminal. If the graph is empty, build it first with that command.

## 4. Update the sales data

Place supported files under `data/raw/`:

```text
data/raw/
├── crm/
│   ├── accounts.csv
│   ├── contacts.csv
│   ├── opportunities.csv
│   └── opportunity_history.csv
├── emails/
│   └── emails.jsonl
├── meetings/
│   └── meeting-files.json
└── users.json
```

Use stable unique IDs and ISO dates/times where possible. Meeting transcripts can use `transcript_turns`, `turns`, or `transcript`. Email JSONL requires one JSON object per line.

- **Browser running:** changes are detected and indexed automatically after a short settling period.
- **CLI only:** run `python main.py refresh` after changing files.
- **Access changes:** `users.json` is read directly for login and account scope, so allowed-account changes apply on subsequent requests without reindexing. Participant identity/domain changes used during ingestion also require a refresh.

Malformed source data can cause refresh to fail safely. Correct the reported file and refresh again; the previous valid stores are preserved when input validation fails.

## 5. Use the terminal interface

Run all commands from the project root with the virtual environment activated.

### One question

```bash
python main.py query "Why did the Figma opportunity fail?" --user alice
python main.py query "List all Closed Lost opportunities this quarter" --user carol
```

Add `--debug` to inspect the query plan, retrieved evidence, prompt, sources, guardrail flags, and timings. Debug output can contain sensitive data.

### Interactive chat

```bash
python main.py chat --user alice
```

Omit `--user` to choose from a menu:

```bash
python main.py chat
```

Use `:help` for help, `:debug` to toggle diagnostics, `:exit` to return to user selection, and `:quit` to leave.

> The CLI `--user` option selects a data scope; it does not authenticate the person at the terminal.

### Inspect structured memory

```bash
python main.py memory list --user alice
python main.py memory conflicts --user alice
python main.py memory history --user alice --key <memory_key>
python main.py memory resolve --user alice --key <memory_key> --entry <entry_id> --note "Confirmed by account owner"
```

Use the memory key and candidate entry ID printed by the list/conflict commands. Resolving a conflict records the choice and rebuilds graph relationships.

### Delete saved conversations

```bash
python main.py wipe-chat-history
```

The command asks for confirmation. To skip the prompt:

```bash
python main.py wipe-chat-history --yes
```

This deletes **all CLI and browser conversations for every user**. It preserves sales data, indexes, credentials, and memory.

## 6. Common tasks

### Check whether data is current

```bash
python main.py status
```

This reports the last refresh, pending source changes, store readiness, and configured users.

### Reset local web passwords

There is no password-change page. To reprovision all local credentials:

1. Stop the web app.
2. Set the desired `WEB_BOOTSTRAP_PASSWORD`, or leave it unset for generated passwords.
3. Delete only `data/store/web_credentials.json`.
4. Restart `python web_app.py`.
5. Use the configured or newly printed passwords.

Do not delete the entire `data/store/` directory just to reset a password.

### Run offline tests

Install development dependencies and run:

```bash
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

The regular suite does not require live provider calls.

## 7. Troubleshooting

| Symptom | What to do |
|---|---|
| Configuration reports a missing key | Set `GROQ_API_KEY` and `OPENROUTER_API_KEY` in `.env` for the default configuration. Check keys for any additional enabled provider. |
| Store is empty or not ready | Run `python main.py refresh`, then `python main.py status`. On first web startup, wait for background indexing to finish. |
| Graph says no data is available | Run `python main.py refresh`, reopen the graph, or select **Refresh**. |
| Graph has not changed after editing data | Wait for the web watcher and next 5-second browser check, run a manual refresh, or execute `python main.py refresh`. Confirm the source file is supported. |
| Login fails | Use a configured user ID and current password. Changing `.env` does not rotate an existing credential; follow the reset procedure if needed. |
| A question is refused as off-topic | Ask about the sales workspace, its accounts/opportunities, or a contextual sales follow-up. Sales Copilot is not a general-purpose assistant. |
| An account cannot be found | Confirm the signed-in user's `allowed_account_ids`. Use `carol` for all-account sample access. |
| First refresh or query is slow | Initial model download, embeddings, and insight extraction can take time. Later queries reuse local indexes and embedding caches. |
| Provider returns 401, 403, or 404 | Check the key, account quota, configured model ID, and provider availability. |
| Browser session expires | Set a stable `FLASK_SECRET_KEY`; do not delete the generated session-secret file unless you intend to invalidate sessions. |

## 8. Privacy and safety

- Use the app locally at `127.0.0.1`; do not expose Flask's development server publicly.
- Use only customer data approved for the configured cloud providers.
- Questions, retrieved evidence, summaries, and answers can be sent to providers after pattern-based PII masking.
- Local embeddings and local files do not make the full application offline.
- The assistant provides information and recommendations only; it does not execute business actions.

For request flows, storage details, graph scoping, and UI wireframes, see [architecture.md](architecture.md). For the complete configuration reference, see [README.md](README.md).
