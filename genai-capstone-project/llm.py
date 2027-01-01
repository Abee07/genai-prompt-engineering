"""
llm.py - Google Gemini API integration using the unified `google-genai` SDK.

Also provides a `get_langchain_llm()` helper backed by `langchain-google-genai`
so both direct Gemini calls and LangChain pipelines share one configuration.
Never hardcodes API keys and converts API errors into clear student-friendly messages.
"""

from __future__ import annotations

from typing import Any, Iterator, Sequence

from google import genai
from google.genai import errors as genai_errors
from google.genai import types

from config import (
    DEFAULT_TEMPERATURE,
    MAX_HISTORY_MESSAGES,
    get_gemini_api_key,
    get_gemini_model,
)
from prompts import build_system_prompt, format_retrieved_chunks


class LLMServiceError(RuntimeError):
    """Raised when the Gemini API cannot be reached or returns an error."""


def format_api_error(exc: Exception) -> str:
    """Translate Gemini SDK or network errors into friendly, actionable text."""
    text = str(exc)
    lower = text.lower()

    if "api_key_invalid" in lower or "api key not valid" in lower or "401" in lower:
        return (
            "Your Gemini API key appears to be invalid. Double-check `GEMINI_API_KEY` "
            "in your `.env` file and restart the app."
        )
    if "quota" in lower or "resource_exhausted" in lower or "429" in lower:
        return (
            "Gemini API rate limit or quota exceeded. Please wait a minute and try again, "
            "or check your quota in Google AI Studio."
        )
    if "not found" in lower and "model" in lower:
        return (
            f"The configured Gemini model (`{get_gemini_model()}`) was not found. "
            "Update `GEMINI_MODEL` in `.env` (for example, `gemini-3.5-flash-lite`)."
        )
    if "permission" in lower or "403" in lower:
        return (
            "Access denied by the Gemini API. Confirm your API key has permission to "
            "call the selected Gemini model."
        )
    if "connection" in lower or "timeout" in lower or "dns" in lower or "network" in lower:
        return (
            "Could not reach the Gemini API due to a network error. Check your internet "
            "connection and try again."
        )
    return f"Gemini API error: {text}"


def get_genai_client(api_key: str | None = None) -> genai.Client:
    """Create and return an authenticated `google.genai.Client` instance."""
    resolved_key = api_key or get_gemini_api_key()
    if not resolved_key:
        raise LLMServiceError(
            "No Gemini API key found. Add `GEMINI_API_KEY=your_key` to a `.env` file "
            "in the project root (see `.env.example`) and restart the app."
        )
    return genai.Client(api_key=resolved_key)


def get_langchain_llm(
    model: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    api_key: str | None = None,
):
    """Return a LangChain `ChatGoogleGenerativeAI` instance using current config."""
    resolved_key = api_key or get_gemini_api_key()
    if not resolved_key:
        raise LLMServiceError(
            "No Gemini API key found. Add `GEMINI_API_KEY` to your `.env` file first."
        )
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(
        model=model or get_gemini_model(),
        api_key=resolved_key,
        temperature=temperature,
    )


def format_chat_contents(
    history: Sequence[dict[str, Any]],
    max_messages: int = MAX_HISTORY_MESSAGES,
) -> list[types.Content]:
    """
    Convert stored SQLite chat messages into Gemini `types.Content` objects.

    Gemini uses role `'user'` and `'model'` (not `'assistant'`).
    Only the most recent `max_messages` non-empty messages are kept to stay
    well within context limits and keep responses fast.
    """
    trimmed = [
        msg
        for msg in history[-max_messages:]
        if msg.get("role") in ("user", "assistant") and str(msg.get("content", "")).strip()
    ]
    contents: list[types.Content] = []
    for msg in trimmed:
        gemini_role = "model" if msg["role"] == "assistant" else "user"
        text = str(msg["content"]).strip()
        contents.append(
            types.Content(role=gemini_role, parts=[types.Part.from_text(text=text)])
        )
    return contents


def generate_response(
    history: Sequence[dict[str, Any]],
    system_prompt: str,
    model: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    api_key: str | None = None,
) -> str:
    """Generate a single non-streaming Gemini response for a conversation."""
    client = get_genai_client(api_key=api_key)
    contents = format_chat_contents(history)
    if not contents:
        raise LLMServiceError("Cannot generate a response for an empty message.")

    try:
        response = client.models.generate_content(
            model=model or get_gemini_model(),
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )
        text = (response.text or "").strip()
        if not text:
            raise LLMServiceError(
                "Gemini returned an empty response. Try rephrasing your question."
            )
        return text
    except LLMServiceError:
        raise
    except (genai_errors.APIError, Exception) as exc:
        raise LLMServiceError(format_api_error(exc)) from exc


def stream_response(
    history: Sequence[dict[str, Any]],
    system_prompt: str,
    model: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    api_key: str | None = None,
) -> Iterator[str]:
    """Stream text chunks from Gemini for responsive chat display."""
    client = get_genai_client(api_key=api_key)
    contents = format_chat_contents(history)
    if not contents:
        raise LLMServiceError("Cannot generate a response for an empty message.")

    try:
        stream = client.models.generate_content_stream(
            model=model or get_gemini_model(),
            contents=contents,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=temperature,
            ),
        )
        for chunk in stream:
            if chunk.text:
                yield chunk.text
    except LLMServiceError:
        raise
    except (genai_errors.APIError, Exception) as exc:
        raise LLMServiceError(format_api_error(exc)) from exc


def generate_rag_answer(
    question: str,
    chunks: Sequence[dict[str, Any]],
    history: Sequence[dict[str, Any]],
    mode: str,
    custom_instructions: str = "",
    model: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    api_key: str | None = None,
) -> str:
    """Generate a grounded answer using retrieved PDF excerpts and Gemini."""
    system_prompt = build_system_prompt(
        mode=mode,
        custom_instructions=custom_instructions,
        has_documents=True,
        include_agent_rules=False,
    )
    context_block = format_retrieved_chunks(chunks)
    augmented_question = (
        "Use the following retrieved excerpts from the student's uploaded PDFs to "
        "answer the question. Cite sources like `[Source: filename, p. X]` and clearly "
        "label any extra information as **General knowledge**.\n\n"
        f"### Retrieved Document Excerpts\n{context_block}\n\n"
        f"### Student Question\n{question}"
    )

    augmented_history = list(history[:-1]) + [
        {"role": "user", "content": augmented_question}
    ]
    return generate_response(
        history=augmented_history,
        system_prompt=system_prompt,
        model=model,
        temperature=temperature,
        api_key=api_key,
    )
