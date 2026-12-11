import json
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import pytest

from schemas import AnswerResult
from src.web.app import create_app
from src.web.auth import ensure_credentials, verify_credentials
from src.web.chat_store import ChatStore


@pytest.fixture(scope="module")
def app(tmp_path_factory):
    root = tmp_path_factory.mktemp("sales-web")
    return create_app({
        "TESTING": True,
        "SECRET_KEY": "test-secret-key",
        "CHAT_DB_PATH": str(root / "chats.sqlite3"),
        "CREDENTIALS_PATH": str(root / "credentials.json"),
        "WEB_BOOTSTRAP_PASSWORD": "test-suite-password",
    })


def _csrf_token(client):
    response = client.get("/login")
    assert response.status_code == 200
    match = re.search(rb'name="csrf_token" value="([^"]+)"', response.data)
    assert match
    return match.group(1).decode()


def _login(client, user_id, password=None):
    token = _csrf_token(client)
    return client.post(
        "/login",
        data={
            "csrf_token": token,
            "user_id": user_id,
            "password": password if password is not None else "test-suite-password",
        },
        follow_redirects=True,
    )


def _session_value(client, key):
    with client.session_transaction() as browser_session:
        return browser_session[key]


def test_login_checks_stored_password_hashes_and_requires_csrf(app):
    client = app.test_client()
    invalid = _login(client, "alice", "not-the-password")
    assert b"Invalid user ID or password" in invalid.data

    logged_in = _login(client, "alice")
    assert logged_in.status_code == 200
    assert b"Welcome back" not in logged_in.data
    assert f'maxlength="{app.config["MAX_CHAT_MESSAGE_CHARS"]}"'.encode() in logged_in.data

    credentials = json.loads(
        Path(app.config["CREDENTIALS_PATH"]).read_text(encoding="utf-8")
    )["users"]
    assert "password_hash" in credentials["alice"]
    assert "alice" not in credentials["alice"]["password_hash"]
    credentials_path = Path(app.config["CREDENTIALS_PATH"])
    assert verify_credentials("alice", "test-suite-password", credentials_path)
    assert not verify_credentials("alice", "alice", credentials_path)
    assert not verify_credentials("bob", "alice", credentials_path)

    rejected = client.post("/chat", data={"message": "no csrf"})
    assert rejected.status_code == 400


def test_legacy_username_password_is_rotated(tmp_path):
    import secrets
    from src.web import auth

    users_path = tmp_path / "users.json"
    users_path.write_text(json.dumps({"users": [{"user_id": "carol"}]}))
    credentials_path = tmp_path / "credentials.json"
    salt = secrets.token_bytes(16)
    credentials_path.write_text(json.dumps({"users": {"carol": {
        "algorithm": "pbkdf2_sha256",
        "iterations": 600000,
        "salt": salt.hex(),
        "password_hash": auth._password_hash("carol", salt),
    }}}))

    ensure_credentials(users_path, credentials_path, "replacement-password")

    assert not verify_credentials("carol", "carol", credentials_path)
    assert verify_credentials("carol", "replacement-password", credentials_path)


def test_parallel_user_sessions_keep_chat_history_isolated(app, monkeypatch):
    from src.web import app as web_module

    summaries = []
    summary_calls = []

    def fake_answer_query(question, user_id, **kwargs):
        summaries.append(kwargs["conversation_summary"])
        return AnswerResult(answer=f"Reply for {user_id}: {question}")

    monkeypatch.setattr(
        web_module.query_pipeline,
        "answer_query",
        fake_answer_query,
    )
    monkeypatch.setattr(
        web_module,
        "summarize_recent_conversation",
        lambda turns: summary_calls.append(turns) or "",
    )
    alice = app.test_client()
    bob = app.test_client()
    assert _login(alice, "alice").status_code == 200
    assert _login(bob, "bob").status_code == 200
    alice_conversation = _session_value(alice, "conversation_id")
    bob_conversation = _session_value(bob, "conversation_id")
    assert alice_conversation != bob_conversation

    for client, message in ((alice, "Alice private question"), (bob, "Bob private question")):
        response = client.post(
            "/chat",
            data={"csrf_token": _session_value(client, "_csrf_token"), "message": message},
            follow_redirects=True,
        )
        assert response.status_code == 200

    alice_page = alice.get("/").data
    bob_page = bob.get("/").data
    assert b"Alice private question" in alice_page
    assert b"Bob private question" not in alice_page
    assert b"Bob private question" in bob_page
    assert b"Alice private question" not in bob_page
    assert summaries == ["", ""]
    assert summary_calls == []

    store = app.extensions["chat_store"]
    assert store.list_messages("alice", alice_conversation)[0]["content"] == "Alice private question"
    assert store.list_messages("bob", alice_conversation) == []
    assert alice.get(f"/chats/{bob_conversation}").status_code == 404


def test_chat_json_response_renders_safe_markdown(app, monkeypatch):
    from src.web import app as web_module

    answer = (
        "**Figma opportunity**\n\n"
        "| Opportunity | Stage |\n| --- | --- |\n| Enterprise Q4 | Closed Lost |\n\n"
        "<script>alert(1)</script>\n\n"
        "[unsafe](javascript:alert(1))"
    )
    monkeypatch.setattr(
        web_module.query_pipeline,
        "answer_query",
        lambda *_args, **_kwargs: AnswerResult(answer=answer),
    )
    monkeypatch.setattr(web_module, "summarize_recent_conversation", lambda _turns: "")
    client = app.test_client()
    assert _login(client, "alice").status_code == 200

    response = client.post(
        "/chat",
        data={
            "csrf_token": _session_value(client, "_csrf_token"),
            "message": "What happened with Figma?",
        },
        headers={"Accept": "application/json"},
    )

    assert response.status_code == 200
    result = response.get_json()
    assert "<strong>Figma opportunity</strong>" in result["answer_html"]
    assert "<table>" in result["answer_html"]
    assert "&lt;script&gt;" in result["answer_html"]
    assert "<script>" not in result["answer_html"]
    assert 'href="javascript:' not in result["answer_html"]
    page = client.get("/").data.decode()
    assert "<table>" in page
    assert "&lt;script&gt;" in page


def test_knowledge_graph_endpoint_is_authenticated_scoped_and_revalidatable(app, monkeypatch):
    from src.web import app as web_module

    calls = []

    def fake_visualization(allowed_account_ids):
        calls.append(allowed_account_ids)
        return {
            "nodes": [
                {
                    "id": account_id,
                    "type": "account",
                    "name": account_id,
                    "aliases": [],
                    "attributes": {},
                }
                for account_id in allowed_account_ids
            ],
            "edges": [],
            "built_at": "2026-01-01T00:00:00+00:00",
            "version": "123-456",
        }

    monkeypatch.setattr(web_module.knowledge_graph, "get_visualization", fake_visualization)
    client = app.test_client()
    unauthenticated = client.get("/api/knowledge-graph")
    assert unauthenticated.status_code == 401
    assert unauthenticated.get_json()["login_url"] == "/login"
    assert _login(client, "alice").status_code == 200
    page = client.get("/").data
    assert b'id="knowledge-graph-button"' in page
    assert b'id="knowledge-graph-modal"' in page
    assert b"knowledge-graph.js" in page

    response = client.get("/api/knowledge-graph")
    assert response.status_code == 200
    assert response.get_json()["account_count"] == 2
    assert response.cache_control.private
    assert response.cache_control.no_cache
    assert calls == [["ACC-001", "ACC-002"]]
    not_modified = client.get(
        "/api/knowledge-graph",
        headers={"If-None-Match": response.headers["ETag"]},
    )
    assert not_modified.status_code == 304

    load_configured_user = web_module.load_user
    monkeypatch.setattr(
        web_module,
        "load_user",
        lambda user_id: replace(load_configured_user(user_id), allowed_account_ids=["ACC-001"]),
    )
    changed_scope = client.get(
        "/api/knowledge-graph",
        headers={"If-None-Match": response.headers["ETag"]},
    )
    assert changed_scope.status_code == 200
    assert changed_scope.get_json()["version"] != response.get_json()["version"]
    assert len(changed_scope.get_json()["nodes"]) == 1
    assert calls[-1] == ["ACC-001"]


def test_chat_store_handles_parallel_writes_without_crossing_users(tmp_path):
    database_path = tmp_path / "parallel.sqlite3"
    store = ChatStore(database_path)
    alice = store.create_conversation("alice")
    bob = store.create_conversation("bob")

    def write_messages(user_id, conversation_id):
        for index in range(10):
            store.append_message(user_id, conversation_id, "user", f"{user_id} question {index}")
            store.append_message(user_id, conversation_id, "assistant", f"{user_id} answer {index}")

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(write_messages, "alice", alice["conversation_id"]),
            pool.submit(write_messages, "bob", bob["conversation_id"]),
        ]
        for future in futures:
            future.result()

    assert len(store.list_messages("alice", alice["conversation_id"])) == 20
    assert len(store.list_messages("bob", bob["conversation_id"])) == 20
    assert store.list_messages("bob", alice["conversation_id"]) == []
    reopened = ChatStore(database_path)
    assert len(reopened.list_messages("alice", alice["conversation_id"])) == 20
