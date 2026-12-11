"""SQLite persistence for isolated web conversations and message history."""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import uuid
from typing import Iterator


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ChatStore:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.initialize()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        connection = sqlite3.connect(str(self.path), timeout=15)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA busy_timeout = 15000")
        try:
            yield connection
        finally:
            connection.close()

    def initialize(self) -> None:
        with self._connection() as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.executescript(
                """
                CREATE TABLE IF NOT EXISTS conversations (
                    conversation_id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    UNIQUE (conversation_id, user_id)
                );
                CREATE INDEX IF NOT EXISTS idx_conversations_user_updated
                    ON conversations(user_id, updated_at DESC);
                CREATE TABLE IF NOT EXISTS chat_messages (
                    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    conversation_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    FOREIGN KEY (conversation_id, user_id)
                        REFERENCES conversations(conversation_id, user_id)
                        ON DELETE CASCADE
                );
                CREATE INDEX IF NOT EXISTS idx_chat_messages_conversation
                    ON chat_messages(user_id, conversation_id, message_id);
                """
            )

    def create_conversation(self, user_id: str, title: str = "New chat") -> dict:
        conversation_id = uuid.uuid4().hex
        now = _now()
        with self._connection() as connection:
            connection.execute(
                """INSERT INTO conversations
                   (conversation_id, user_id, title, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?)""",
                (conversation_id, user_id, title, now, now),
            )
            connection.commit()
        return {
            "conversation_id": conversation_id,
            "user_id": user_id,
            "title": title,
            "created_at": now,
            "updated_at": now,
        }

    def get_conversation(self, user_id: str, conversation_id: str) -> dict | None:
        with self._connection() as connection:
            row = connection.execute(
                """SELECT conversation_id, user_id, title, created_at, updated_at
                   FROM conversations WHERE user_id = ? AND conversation_id = ?""",
                (user_id, conversation_id),
            ).fetchone()
        return dict(row) if row else None

    def list_conversations(self, user_id: str) -> list[dict]:
        with self._connection() as connection:
            rows = connection.execute(
                """SELECT conversation_id, user_id, title, created_at, updated_at
                   FROM conversations WHERE user_id = ?
                   ORDER BY updated_at DESC, conversation_id DESC""",
                (user_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def list_messages(
        self,
        user_id: str,
        conversation_id: str,
        limit: int | None = None,
    ) -> list[dict]:
        """List messages oldest-first, optionally keeping only the latest `limit`."""
        statement = """SELECT role, content, created_at FROM chat_messages
                       WHERE user_id = ? AND conversation_id = ?"""
        params: tuple[object, ...] = (user_id, conversation_id)
        if limit is None:
            statement += " ORDER BY message_id"
        else:
            statement += " ORDER BY message_id DESC LIMIT ?"
            params += (max(1, int(limit)),)
        with self._connection() as connection:
            rows = connection.execute(statement, params).fetchall()
        if limit is not None:
            rows.reverse()
        return [dict(row) for row in rows]

    def append_message(self, user_id: str, conversation_id: str, role: str, content: str) -> None:
        if role not in {"user", "assistant"}:
            raise ValueError("Message role must be user or assistant.")
        now = _now()
        with self._connection() as connection:
            with connection:
                conversation = connection.execute(
                    """SELECT title FROM conversations
                       WHERE user_id = ? AND conversation_id = ?""",
                    (user_id, conversation_id),
                ).fetchone()
                if conversation is None:
                    raise KeyError("Conversation does not belong to this user.")
                connection.execute(
                    """INSERT INTO chat_messages
                       (conversation_id, user_id, role, content, created_at)
                       VALUES (?, ?, ?, ?, ?)""",
                    (conversation_id, user_id, role, content, now),
                )
                if role == "user" and conversation["title"] == "New chat":
                    title = " ".join(content.split())[:72] or "New chat"
                    connection.execute(
                        """UPDATE conversations SET title = ?, updated_at = ?
                           WHERE user_id = ? AND conversation_id = ?""",
                        (title, now, user_id, conversation_id),
                    )
                else:
                    connection.execute(
                        """UPDATE conversations SET updated_at = ?
                           WHERE user_id = ? AND conversation_id = ?""",
                        (now, user_id, conversation_id),
                    )

    def clear_all_conversations(self) -> dict[str, int]:
        with self._connection() as connection:
            with connection:
                conversation_count = connection.execute(
                    "SELECT COUNT(*) FROM conversations"
                ).fetchone()[0]
                message_count = connection.execute(
                    "SELECT COUNT(*) FROM chat_messages"
                ).fetchone()[0]
                connection.execute("DELETE FROM chat_messages")
                connection.execute("DELETE FROM conversations")
        return {"conversations": conversation_count, "messages": message_count}

    def recent_turns(self, user_id: str, conversation_id: str, limit: int) -> list[dict[str, str]]:
        limit = max(1, int(limit))
        messages = self.list_messages(user_id, conversation_id, limit=limit * 2)
        turns: list[dict[str, str]] = []
        pending_user: str | None = None
        for message in messages:
            if message["role"] == "user":
                pending_user = message["content"]
            elif pending_user is not None:
                turns.append({"user": pending_user, "assistant": message["content"]})
                pending_user = None
        return turns[-limit:]
