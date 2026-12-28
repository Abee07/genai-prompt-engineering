"""
config.py - Central settings and secure API key loading.

This module keeps all configuration in one place so you never have to
hunt through multiple files to change a setting (like the model name or
database path). It never hardcodes API keys.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Base directory of the project (the folder containing this file).
# Using Path(__file__).resolve().parent means paths work no matter which
# folder you run `streamlit run` from.
BASE_DIR = Path(__file__).resolve().parent

# Load variables from local env files (if present).
# override=False ensures real system environment variables still win, and `.env`
# takes priority over `api_key.env` if both exist.
for _env_file in (BASE_DIR / ".env", BASE_DIR / "api_key.env"):
    if _env_file.is_file():
        load_dotenv(_env_file, override=False)

# Where the SQLite database file will live (created automatically on startup).
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "chat_history.db"

# Default AI settings (Groq's OpenAI-compatible API).
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-20b"
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful, clear, and friendly AI assistant. "
    "Explain concepts simply and concisely."
)
MAX_TITLE_LENGTH = 42


def _get_streamlit_secret(key: str) -> str | None:
    """Safely read a key from Streamlit secrets, returning None if missing."""
    try:
        import streamlit as st

        value = st.secrets.get(key)
        if value is not None:
            text = str(value).strip()
            return text or None
    except Exception:
        # Happens when `.streamlit/secrets.toml` doesn't exist yet or when
        # running helper scripts/tests outside Streamlit.
        return None
    return None


def get_setting(key: str, default: str | None = None) -> str | None:
    """
    Look up a setting in priority order:
    1. Streamlit secrets (`st.secrets` / `.streamlit/secrets.toml`)
    2. Environment variables (including values loaded from `.env`)
    3. Provided default value
    """
    secret_value = _get_streamlit_secret(key)
    if secret_value is not None:
        return secret_value

    env_value = os.getenv(key)
    if env_value is not None and env_value.strip():
        return env_value.strip()

    return default


def get_groq_api_key() -> str | None:
    """Return the configured Groq API key, or None if not set."""
    return get_setting("GROQ_API_KEY")


def get_groq_model() -> str:
    """Return the Groq model name to use for chat completions."""
    return get_setting("GROQ_MODEL", DEFAULT_MODEL) or DEFAULT_MODEL
