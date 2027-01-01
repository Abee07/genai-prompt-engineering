"""
config.py - Central configuration and secure environment variable loading.

All paths, model defaults, limits, and API key lookups live here so secrets
are never hardcoded or duplicated across modules.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Base directory of the project (resolved relative to this file).
BASE_DIR = Path(__file__).resolve().parent

# Load environment variables from `.env` (preferred) or `api_key.env` fallback.
# `override=False` ensures real environment variables and `.env` take priority.
for _env_file in (BASE_DIR / ".env", BASE_DIR / "api_key.env"):
    if _env_file.is_file():
        load_dotenv(_env_file, override=False)

# Data and asset directories (created automatically when needed).
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "study_assistant.db"
LEGACY_DB_PATH = DATA_DIR / "chat_history.db"
VECTOR_STORE_DIR = DATA_DIR / "faiss_index"
LOGO_PATH = BASE_DIR / "assets" / "logo.svg"

# Application metadata.
APP_NAME = "AI Study & Coding Assistant"
APP_SHORT_NAME = "Study & Code AI"
APP_TAGLINE = (
    "Understand academic concepts, learn programming, analyze code, "
    "solve math accurately, and study directly from your PDF notes."
)

# Current supported Google Gemini models (no deprecated endpoints).
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_EMBEDDING_DIMENSIONS = 768

# Default assistant configuration.
DEFAULT_MODE = "Study Tutor"
DEFAULT_TEMPERATURE = 0.4
MAX_TITLE_LENGTH = 44

# RAG & safety limits.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
TOP_K_CHUNKS = 4
MAX_PDF_SIZE_MB = 20
MAX_INPUT_CHARS = 12_000
MAX_CODE_CHARS = 10_000
MAX_HISTORY_MESSAGES = 20
MAX_AGENT_STEPS = 4


def _get_streamlit_secret(key: str) -> str | None:
    """Safely read a setting from Streamlit secrets when running inside Streamlit."""
    try:
        import streamlit as st

        value = st.secrets.get(key)
        if value is not None:
            text = str(value).strip()
            return text or None
    except Exception:
        return None
    return None


def get_setting(key: str, default: str | None = None) -> str | None:
    """
    Look up a setting in priority order:
    1. Environment variables (including values loaded from `.env`)
    2. Streamlit secrets (`.streamlit/secrets.toml`)
    3. Provided default value
    """
    env_value = os.getenv(key)
    if env_value is not None and env_value.strip():
        return env_value.strip()

    secret_value = _get_streamlit_secret(key)
    if secret_value is not None:
        return secret_value

    return default


def get_gemini_api_key() -> str | None:
    """
    Return the configured Gemini API key without ever logging or exposing it.

    Checks `GEMINI_API_KEY` first, then `GOOGLE_API_KEY` (the standard alias
    supported by both `google-genai` and `langchain-google-genai`).
    """
    return get_setting("GEMINI_API_KEY") or get_setting("GOOGLE_API_KEY")


def has_gemini_api_key() -> bool:
    """Return True if a non-empty Gemini API key is configured."""
    key = get_gemini_api_key()
    return bool(key and len(key) >= 10)


def get_gemini_model() -> str:
    """Return the configured Gemini chat model name."""
    return get_setting("GEMINI_MODEL", DEFAULT_GEMINI_MODEL) or DEFAULT_GEMINI_MODEL


def get_embedding_model() -> str:
    """Return the configured Gemini embedding model name."""
    return (
        get_setting("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)
        or DEFAULT_EMBEDDING_MODEL
    )


def get_embedding_dimensions() -> int:
    """Return the configured output dimensionality for embeddings."""
    raw = get_setting("GEMINI_EMBEDDING_DIMENSIONS", str(DEFAULT_EMBEDDING_DIMENSIONS))
    try:
        value = int(raw) if raw else DEFAULT_EMBEDDING_DIMENSIONS
        return value if 64 <= value <= 3072 else DEFAULT_EMBEDDING_DIMENSIONS
    except ValueError:
        return DEFAULT_EMBEDDING_DIMENSIONS


def get_db_path() -> Path:
    """
    Return the SQLite database path.

    Reuses the existing `data/chat_history.db` if present so prior conversations
    are preserved, otherwise creates `data/study_assistant.db`.
    """
    if LEGACY_DB_PATH.exists():
        return LEGACY_DB_PATH
    return DB_PATH
