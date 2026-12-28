"""
database.py - SQLite database layer for persistent chat history.

All SQL lives in this file so the UI code (`app.py`) stays clean and easy
to read. Every query uses `?` placeholders (parameterized queries) to
prevent SQL injection and safely handle quotes or special characters.
"""

from __future__ import annotations

import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterator

from config import DB_PATH, DEFAULT_SYSTEM_PROMPT, MAX_TITLE_LENGTH


def _utc_now() -> str:
    """Return the current UTC timestamp with microsecond precision for reliable sorting."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


@contextmanager
def get_connection(db_path: Path | str = DB_PATH) -> Iterator[sqlite3.Connection]:
    """
    Open a SQLite connection and automatically commit/close it.

    `sqlite3.Row` lets us access columns by name (row["title"]) instead of
    numeric index (row[1]), which makes the code much easier to understand.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    # SQLite disables foreign key enforcement by default, so turn it on
    # to make ON DELETE CASCADE work properly.
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Path | str = DB_PATH) -> None:
    """Create the database tables if they do not exist yet."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                system_prompt TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                conversation_id INTEGER NOT NULL,
                role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                content TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations (id)
                    ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS app_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
            """
        )


def build_title_from_message(message: str, max_length: int = MAX_TITLE_LENGTH) -> str:
    """Turn the first user message into a short, readable sidebar title."""
    cleaned = " ".join(message.strip().split())
    if not cleaned:
        return "New Chat"
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[: max_length - 3].rstrip() + "..."


def create_conversation(
    title: str = "New Chat",
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
    db_path: Path | str = DB_PATH,
) -> int:
    """Create a new chat session and return its numeric ID."""
    now = _utc_now()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO conversations (title, system_prompt, created_at, updated_at)
            VALUES (?, ?, ?, ?)
            """,
            (title, system_prompt, now, now),
        )
        return int(cursor.lastrowid)


def get_conversations(db_path: Path | str = DB_PATH) -> list[dict]:
    """Return all conversations, ordered from most recently updated to oldest."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, title, system_prompt, created_at, updated_at
            FROM conversations
            ORDER BY updated_at DESC, id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_conversation(
    conversation_id: int,
    db_path: Path | str = DB_PATH,
) -> dict | None:
    """Fetch a single conversation by ID, or None if it does not exist."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, title, system_prompt, created_at, updated_at
            FROM conversations
            WHERE id = ?
            """,
            (conversation_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def update_conversation_title(
    conversation_id: int,
    title: str,
    db_path: Path | str = DB_PATH,
) -> None:
    """Rename a conversation and update its timestamp."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE conversations
            SET title = ?, updated_at = ?
            WHERE id = ?
            """,
            (title.strip() or "New Chat", _utc_now(), conversation_id),
        )


def update_conversation_prompt(
    conversation_id: int,
    system_prompt: str,
    db_path: Path | str = DB_PATH,
) -> None:
    """Save custom instructions (system prompt) for a conversation."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            UPDATE conversations
            SET system_prompt = ?, updated_at = ?
            WHERE id = ?
            """,
            (system_prompt.strip(), _utc_now(), conversation_id),
        )


def delete_conversation(
    conversation_id: int,
    db_path: Path | str = DB_PATH,
) -> None:
    """Delete a conversation and all of its messages (via ON DELETE CASCADE)."""
    with get_connection(db_path) as conn:
        conn.execute(
            "DELETE FROM conversations WHERE id = ?",
            (conversation_id,),
        )


def add_message(
    conversation_id: int,
    role: str,
    content: str,
    db_path: Path | str = DB_PATH,
) -> int:
    """Save a message and bump the parent conversation's updated_at time."""
    if role not in ("user", "assistant"):
        raise ValueError(f"Invalid message role: {role!r}. Expected 'user' or 'assistant'.")

    now = _utc_now()
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO messages (conversation_id, role, content, created_at)
            VALUES (?, ?, ?, ?)
            """,
            (conversation_id, role, content, now),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )
        return int(cursor.lastrowid)


def get_messages(
    conversation_id: int,
    db_path: Path | str = DB_PATH,
) -> list[dict]:
    """Return all messages in a conversation in chronological order."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, conversation_id, role, content, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_app_setting(
    key: str,
    default: str = "",
    db_path: Path | str = DB_PATH,
) -> str:
    """Read a saved UI preference (such as dark mode) from SQLite."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT value FROM app_settings WHERE key = ?",
            (key,),
        ).fetchone()
    return str(row["value"]) if row is not None else default


def set_app_setting(
    key: str,
    value: str,
    db_path: Path | str = DB_PATH,
) -> None:
    """Save or update a UI preference in SQLite."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO app_settings (key, value)
            VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )
