"""
database.py - SQLite database layer for persistent conversations and documents.

Every SQL statement uses parameterized `?` placeholders to prevent SQL
injection. Existing databases from earlier versions are migrated automatically
so prior conversations are preserved.
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from config import DEFAULT_MODE, MAX_TITLE_LENGTH, get_db_path
from prompts import get_mode_info


def _utc_now() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _resolve_db_path(db_path: Path | str | None) -> Path:
    """Resolve explicit db_path or fall back to configured default."""
    return Path(db_path) if db_path is not None else get_db_path()


@contextmanager
def get_connection(db_path: Path | str | None = None) -> Iterator[sqlite3.Connection]:
    """Open a SQLite connection with foreign keys enabled and auto-commit."""
    path = _resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def _table_columns(conn: sqlite3.Connection, table_name: str) -> set[str]:
    """Return the set of column names for a table."""
    rows = conn.execute(f"PRAGMA table_info({table_name})").fetchall()
    return {str(row["name"]) for row in rows}


def init_db(db_path: Path | str | None = None) -> None:
    """Create tables if missing and safely migrate legacy schemas."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS conversations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                mode TEXT NOT NULL DEFAULT 'Study Tutor',
                system_prompt TEXT NOT NULL DEFAULT '',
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
                tool_used TEXT,
                source_type TEXT,
                metadata_json TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (conversation_id)
                    REFERENCES conversations (id)
                    ON DELETE CASCADE
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                filename TEXT NOT NULL,
                file_hash TEXT NOT NULL UNIQUE,
                page_count INTEGER NOT NULL DEFAULT 0,
                chunk_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL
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

        # Safe migrations for pre-existing databases.
        conv_cols = _table_columns(conn, "conversations")
        if "mode" not in conv_cols:
            conn.execute(
                "ALTER TABLE conversations ADD COLUMN mode TEXT NOT NULL DEFAULT 'Study Tutor'"
            )

        msg_cols = _table_columns(conn, "messages")
        if "tool_used" not in msg_cols:
            conn.execute("ALTER TABLE messages ADD COLUMN tool_used TEXT")
        if "source_type" not in msg_cols:
            conn.execute("ALTER TABLE messages ADD COLUMN source_type TEXT")
        if "metadata_json" not in msg_cols:
            conn.execute("ALTER TABLE messages ADD COLUMN metadata_json TEXT")


def build_title_from_message(message: str, max_length: int = MAX_TITLE_LENGTH) -> str:
    """Turn the first user message into a concise sidebar title."""
    cleaned = " ".join(message.strip().split())
    if not cleaned:
        return "New study chat"
    if len(cleaned) <= max_length:
        return cleaned
    return cleaned[: max_length - 3].rstrip() + "..."


def create_conversation(
    title: str = "New study chat",
    mode: str = DEFAULT_MODE,
    system_prompt: str = "",
    db_path: Path | str | None = None,
) -> int:
    """Create a new conversation session and return its ID."""
    now = _utc_now()
    safe_mode = mode if get_mode_info(mode) else DEFAULT_MODE
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO conversations (title, mode, system_prompt, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (title.strip() or "New study chat", safe_mode, system_prompt.strip(), now, now),
        )
        return int(cursor.lastrowid)


def get_conversations(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return all conversations ordered from most recently updated to oldest."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT c.id, c.title, c.mode, c.system_prompt, c.created_at, c.updated_at,
                   COUNT(m.id) AS message_count
            FROM conversations c
            LEFT JOIN messages m ON m.conversation_id = c.id
            GROUP BY c.id
            ORDER BY c.updated_at DESC, c.id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def get_conversation(
    conversation_id: int,
    db_path: Path | str | None = None,
) -> dict[str, Any] | None:
    """Fetch a single conversation by ID, or None if not found."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            """
            SELECT id, title, mode, system_prompt, created_at, updated_at
            FROM conversations
            WHERE id = ?
            """,
            (conversation_id,),
        ).fetchone()
    return dict(row) if row is not None else None


def update_conversation_title(
    conversation_id: int,
    title: str,
    db_path: Path | str | None = None,
) -> None:
    """Rename a conversation."""
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE conversations SET title = ?, updated_at = ? WHERE id = ?",
            (title.strip() or "New study chat", _utc_now(), conversation_id),
        )


def update_conversation_mode(
    conversation_id: int,
    mode: str,
    db_path: Path | str | None = None,
) -> None:
    """Update the assistant mode saved for a conversation."""
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE conversations SET mode = ?, updated_at = ? WHERE id = ?",
            (mode, _utc_now(), conversation_id),
        )


def update_conversation_prompt(
    conversation_id: int,
    system_prompt: str,
    db_path: Path | str | None = None,
) -> None:
    """Update custom instructions saved for a conversation."""
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE conversations SET system_prompt = ?, updated_at = ? WHERE id = ?",
            (system_prompt.strip(), _utc_now(), conversation_id),
        )


def clear_conversation_messages(
    conversation_id: int,
    db_path: Path | str | None = None,
) -> None:
    """Remove all messages from a conversation without deleting the chat itself."""
    with get_connection(db_path) as conn:
        conn.execute(
            "DELETE FROM messages WHERE conversation_id = ?",
            (conversation_id,),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (_utc_now(), conversation_id),
        )


def delete_conversation(
    conversation_id: int,
    db_path: Path | str | None = None,
) -> None:
    """Delete a conversation and all of its messages (via ON DELETE CASCADE)."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))


def add_message(
    conversation_id: int,
    role: str,
    content: str,
    tool_used: str | None = None,
    source_type: str | None = None,
    metadata: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Persist a message with optional tool/source metadata and return its ID."""
    if role not in ("user", "assistant"):
        raise ValueError(f"Invalid role {role!r}. Expected 'user' or 'assistant'.")

    now = _utc_now()
    metadata_json = json.dumps(metadata) if metadata else None
    with get_connection(db_path) as conn:
        cursor = conn.execute(
            """
            INSERT INTO messages (
                conversation_id, role, content, tool_used, source_type, metadata_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (conversation_id, role, content, tool_used, source_type, metadata_json, now),
        )
        conn.execute(
            "UPDATE conversations SET updated_at = ? WHERE id = ?",
            (now, conversation_id),
        )
        return int(cursor.lastrowid)


def get_messages(
    conversation_id: int,
    db_path: Path | str | None = None,
) -> list[dict[str, Any]]:
    """Return all messages in a conversation in chronological order."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, conversation_id, role, content, tool_used, source_type,
                   metadata_json, created_at
            FROM messages
            WHERE conversation_id = ?
            ORDER BY id ASC
            """,
            (conversation_id,),
        ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        item = dict(row)
        raw_meta = item.pop("metadata_json", None)
        if raw_meta:
            try:
                item["metadata"] = json.loads(raw_meta)
            except json.JSONDecodeError:
                item["metadata"] = {}
        else:
            item["metadata"] = {}
        results.append(item)
    return results


def record_document(
    filename: str,
    file_hash: str,
    page_count: int,
    chunk_count: int,
    db_path: Path | str | None = None,
) -> int:
    """Save metadata for an indexed PDF document (idempotent by file_hash)."""
    now = _utc_now()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (filename, file_hash, page_count, chunk_count, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(file_hash) DO UPDATE SET
                filename = excluded.filename,
                page_count = excluded.page_count,
                chunk_count = excluded.chunk_count
            """,
            (filename, file_hash, page_count, chunk_count, now),
        )
        row = conn.execute(
            "SELECT id FROM documents WHERE file_hash = ?",
            (file_hash,),
        ).fetchone()
        return int(row["id"])


def get_documents(db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """Return all indexed PDF documents ordered newest first."""
    with get_connection(db_path) as conn:
        rows = conn.execute(
            """
            SELECT id, filename, file_hash, page_count, chunk_count, created_at
            FROM documents
            ORDER BY id DESC
            """
        ).fetchall()
    return [dict(row) for row in rows]


def clear_documents(db_path: Path | str | None = None) -> None:
    """Delete all document metadata records."""
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM documents")


def get_app_setting(
    key: str,
    default: str = "",
    db_path: Path | str | None = None,
) -> str:
    """Read a persisted application setting from SQLite."""
    with get_connection(db_path) as conn:
        row = conn.execute(
            "SELECT value FROM app_settings WHERE key = ?",
            (key,),
        ).fetchone()
    return str(row["value"]) if row is not None else default


def set_app_setting(
    key: str,
    value: str,
    db_path: Path | str | None = None,
) -> None:
    """Save or update a persisted application setting in SQLite."""
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO app_settings (key, value)
            VALUES (?, ?)
            ON CONFLICT(key) DO UPDATE SET value = excluded.value
            """,
            (key, value),
        )
