"""
ai_service.py - Wrapper around Groq's OpenAI-compatible API with error handling.

Because Groq exposes an OpenAI-compatible endpoint, we can reuse the official
`openai` Python SDK simply by pointing `base_url` at Groq. Keeping all API
calls in this file means:
1. `app.py` does not need to know provider-specific details or exception types.
2. API errors are turned into friendly messages that make sense to users.
3. It is easy to swap models (or even AI providers) later by editing one file.
"""

from __future__ import annotations

from typing import Iterator

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AuthenticationError,
    OpenAI,
    RateLimitError,
)

from config import GROQ_BASE_URL, get_groq_api_key, get_groq_model


class AIServiceError(Exception):
    """Friendly error raised when generating an AI response fails."""


def build_api_messages(
    history: list[dict],
    system_prompt: str | None = None,
) -> list[dict[str, str]]:
    """
    Convert stored chat messages into the format Groq/OpenAI expects:
    a list of dictionaries with 'role' and 'content' keys.
    """
    api_messages: list[dict[str, str]] = []

    if system_prompt and system_prompt.strip():
        api_messages.append(
            {
                "role": "system",
                "content": system_prompt.strip(),
            }
        )

    for msg in history:
        role = msg.get("role")
        content = msg.get("content", "")
        if role in ("user", "assistant") and content is not None:
            api_messages.append(
                {
                    "role": role,
                    "content": str(content),
                }
            )

    return api_messages


def _create_client(api_key: str | None = None) -> OpenAI:
    """Create a Groq client (via OpenAI SDK) after checking that a key is available."""
    key = (api_key or get_groq_api_key() or "").strip()
    if not key:
        raise AIServiceError(
            "Groq API key is missing. Add `GROQ_API_KEY` to your `.env` or `api_key.env` file, "
            "environment variables, or `.streamlit/secrets.toml`, then restart the app."
        )
    return OpenAI(api_key=key, base_url=GROQ_BASE_URL)


def stream_chat_response(
    history: list[dict],
    system_prompt: str | None = None,
    api_key: str | None = None,
    model: str | None = None,
) -> Iterator[str]:
    """
    Stream the assistant's reply chunk by chunk.

    Validation happens before returning the generator so missing API keys
    raise `AIServiceError` immediately.
    """
    client = _create_client(api_key)
    selected_model = (model or get_groq_model()).strip()
    messages = build_api_messages(history, system_prompt)

    def _generate() -> Iterator[str]:
        try:
            stream = client.chat.completions.create(
                model=selected_model,
                messages=messages,
                stream=True,
            )
            for chunk in stream:
                if not chunk.choices:
                    continue
                delta_text = chunk.choices[0].delta.content
                if delta_text:
                    yield delta_text
        except AuthenticationError as exc:
            raise AIServiceError(
                "Authentication failed: your Groq API key appears invalid or revoked. "
                "Please double-check `GROQ_API_KEY` and try again."
            ) from exc
        except RateLimitError as exc:
            raise AIServiceError(
                "Rate limit or quota reached on your Groq account. "
                "Wait a moment and retry, or check your usage limits."
            ) from exc
        except APITimeoutError as exc:
            raise AIServiceError(
                "The request to Groq timed out. Please check your connection and try again."
            ) from exc
        except APIConnectionError as exc:
            raise AIServiceError(
                "Could not connect to Groq. Please verify your internet connection and try again."
            ) from exc
        except APIStatusError as exc:
            raise AIServiceError(
                f"Groq returned an API error (HTTP {exc.status_code}). Please try again."
            ) from exc
        except Exception as exc:
            raise AIServiceError(
                f"An unexpected error occurred while talking to Groq: {exc}"
            ) from exc

    return _generate()
