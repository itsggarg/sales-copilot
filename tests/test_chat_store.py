from main import build_parser
import settings
from src.web.chat_store import ChatStore


def test_wipe_chat_history_confirms_and_deletes_all_users_only(tmp_path, monkeypatch, capsys):
    chat_path = tmp_path / "chat.sqlite3"
    monkeypatch.setattr(settings, "CHAT_DB_PATH", chat_path)
    sales_store = tmp_path / "sales.db"
    sales_store.write_text("preserve sales memory", encoding="utf-8")
    credentials = tmp_path / "web_credentials.json"
    credentials.write_text("preserve credentials", encoding="utf-8")

    store = ChatStore(chat_path)
    for user_id in ("alice", "bob"):
        conversation = store.create_conversation(user_id)
        store.append_message(user_id, conversation["conversation_id"], "user", "Question")
        store.append_message(user_id, conversation["conversation_id"], "assistant", "Answer")

    monkeypatch.setattr("builtins.input", lambda _prompt: "no")
    parser = build_parser()
    cancelled = parser.parse_args(["wipe-chat-history"])
    assert cancelled.func(cancelled) == 0
    assert len(store.list_conversations("alice")) == 1

    confirmed = parser.parse_args(["wipe-chat-history", "--yes"])
    assert confirmed.func(confirmed) == 0
    output = capsys.readouterr().out

    reopened = ChatStore(chat_path)
    assert reopened.list_conversations("alice") == []
    assert reopened.list_conversations("bob") == []
    assert "2 conversations and 4 messages deleted" in output
    assert sales_store.read_text(encoding="utf-8") == "preserve sales memory"
    assert credentials.read_text(encoding="utf-8") == "preserve credentials"
