"""
agent.py - Gemini tool/function-calling AI Agent.

Uses the `google-genai` SDK's native function calling so Gemini genuinely
decides which real Python tool to invoke based on the student's question:
- Mathematical expression -> `calculate` (safe AST Calculator Tool)
- Uploaded PDF question   -> `search_documents` (FAISS RAG Document Search)
- Programming/code review -> `analyze_code` (Static Python/Java Code Analyzer)
- General academic query  -> Direct Gemini LLM response (no tool needed)

Records every tool execution step so the UI can show transparently which tool
was chosen, what arguments were passed, and what real output was returned.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any, Sequence

from google.genai import errors as genai_errors
from google.genai import types

from config import (
    DEFAULT_TEMPERATURE,
    MAX_AGENT_STEPS,
    TOP_K_CHUNKS,
    get_gemini_model,
)
from llm import LLMServiceError, format_api_error, format_chat_contents, get_genai_client
from prompts import build_system_prompt
from tools import analyze_code, calculate_expression, search_documents


@dataclass
class AgentStep:
    """Transparent record of one real tool invocation by the agent."""

    tool_name: str
    display_name: str
    arguments: dict[str, Any]
    summary: str
    result: dict[str, Any]
    status: str = "complete"
    duration_ms: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "display_name": self.display_name,
            "arguments": self.arguments,
            "summary": self.summary,
            "status": self.status,
            "duration_ms": self.duration_ms,
            "sources": self.result.get("sources", []),
            "formatted_result": self.result.get("formatted_result"),
            "language": self.result.get("language"),
            "issues_count": len(self.result.get("issues", []))
            if "issues" in self.result
            else None,
        }


@dataclass
class AgentResponse:
    """Final answer plus metadata describing how the agent produced it."""

    answer: str
    primary_tool: str
    tools_used: list[str] = field(default_factory=list)
    source_type: str = "general"  # "document", "general", "mixed", "tool"
    steps: list[AgentStep] = field(default_factory=list)
    retrieved_chunks: list[dict[str, Any]] = field(default_factory=list)
    elapsed_seconds: float = 0.0

    def to_metadata(self) -> dict[str, Any]:
        return {
            "tools_used": self.tools_used,
            "steps": [step.to_dict() for step in self.steps],
            "retrieved_chunks": [
                {
                    "source": c.get("source"),
                    "page": c.get("page"),
                    "score": c.get("score"),
                    "excerpt": str(c.get("content", ""))[:450],
                }
                for c in self.retrieved_chunks
            ],
            "elapsed_seconds": round(self.elapsed_seconds, 2),
        }


def build_tool_declarations() -> list[types.FunctionDeclaration]:
    """Define Gemini function-calling schemas for the three real tools."""
    return [
        types.FunctionDeclaration(
            name="calculate",
            description=(
                "Safely evaluate a mathematical expression (arithmetic, powers, "
                "sqrt, sin, cos, tan, log, log10, log2, factorial, gcd, lcm, pi, e). "
                "Use whenever exact numeric calculation is needed."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "expression": types.Schema(
                        type=types.Type.STRING,
                        description=(
                            "Pure math expression using standard operators and functions, "
                            "e.g. '10000 * (1 + 0.08/4)**(4*5)' or 'sqrt(144) + log10(1000)'."
                        ),
                    )
                },
                required=["expression"],
            ),
        ),
        types.FunctionDeclaration(
            name="search_documents",
            description=(
                "Search the student's uploaded PDF notes and textbooks using semantic "
                "vector search (FAISS). Always call this when PDFs are uploaded and the "
                "question asks about notes, slides, chapters, definitions, or document facts."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "query": types.Schema(
                        type=types.Type.STRING,
                        description="Concise semantic search query describing what to look up in the PDFs.",
                    )
                },
                required=["query"],
            ),
        ),
        types.FunctionDeclaration(
            name="analyze_code",
            description=(
                "Perform safe static code analysis on Python or Java source code "
                "(NO execution). Detects syntax errors, common beginner mistakes, "
                "and code structure stats so you can explain and improve the code."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "code": types.Schema(
                        type=types.Type.STRING,
                        description="The Python or Java source code to inspect statically.",
                    ),
                    "language": types.Schema(
                        type=types.Type.STRING,
                        description="Programming language: 'python', 'java', or 'auto'.",
                    ),
                },
                required=["code"],
            ),
        ),
    ]


def _execute_tool(
    tool_name: str,
    arguments: dict[str, Any],
    knowledge_base: Any = None,
    user_question: str = "",
) -> tuple[str, dict[str, Any]]:
    """Dispatch a Gemini function call to the real Python tool implementation."""
    if tool_name == "calculate":
        expr = str(arguments.get("expression", ""))
        result = calculate_expression(expr)
        return "Calculator", result

    if tool_name == "search_documents":
        query = str(arguments.get("query", user_question))
        result = search_documents(query, knowledge_base=knowledge_base, top_k=TOP_K_CHUNKS)
        return "Document Search", result

    if tool_name == "analyze_code":
        code = str(arguments.get("code", ""))
        language = str(arguments.get("language", "auto"))
        result = analyze_code(code=code, language=language, question=user_question)
        return "Code Analysis", result

    return (
        tool_name,
        {
            "success": False,
            "error": f"Unknown tool requested: {tool_name}",
        },
    )


def _determine_source_type(steps: Sequence[AgentStep], answer: str) -> str:
    """Classify answer provenance so the UI clearly distinguishes PDF vs general answers."""
    doc_steps = [s for s in steps if s.tool_name == "search_documents"]
    if doc_steps:
        found_any = any(bool(s.result.get("found")) for s in doc_steps)
        if found_any:
            lower = answer.lower()
            if "general knowledge" in lower:
                return "mixed"
            return "document"
        return "general"

    if steps:
        return "tool"
    return "general"


def classify_tool_intent(user_query: str, has_documents: bool = False) -> str:
    """
    Lightweight helper to preview which tool a query likely needs.

    Note: During live execution, Gemini function calling makes the real routing
    decision dynamically.
    """
    text = (user_query or "").strip()
    lower = text.lower()

    if "```" in text or re.search(
        r"\b(def\s+\w+|public\s+class\b|System\.out\.print|analyze this code|review this code|debug this)\b",
        text,
        re.IGNORECASE,
    ):
        return "Code Analysis"

    if re.search(
        r"\b(calculate|compute|evaluate|solve|sqrt|log10|log2|factorial|sin\(|cos\(|tan\()\b",
        lower,
    ) or (re.search(r"\d\s*[\+\-\*/\^]\s*\d", text) and len(text) < 120):
        return "Calculator"

    if has_documents and re.search(
        r"\b(pdf|document|notes|uploaded|chapter|page|slide|textbook|according to|file|summarize)\b",
        lower,
    ):
        return "Document Search"

    return "Gemini LLM"


def run_agent(
    user_query: str,
    history: Sequence[dict[str, Any]],
    mode: str,
    custom_instructions: str = "",
    knowledge_base: Any = None,
    model: str | None = None,
    temperature: float = DEFAULT_TEMPERATURE,
    api_key: str | None = None,
    client: Any = None,
) -> AgentResponse:
    """
    Run the Gemini function-calling agent loop and return a transparent result.

    Accepts an optional `client` parameter so unit tests can inject a mock
    Gemini client and verify real tool execution end-to-end without network access.
    """
    start_time = time.perf_counter()
    active_client = client or get_genai_client(api_key=api_key)
    has_docs = bool(knowledge_base is not None and knowledge_base.has_documents())

    system_prompt = build_system_prompt(
        mode=mode,
        custom_instructions=custom_instructions,
        has_documents=has_docs,
        include_agent_rules=True,
    )

    tools_config = [types.Tool(function_declarations=build_tool_declarations())]
    config = types.GenerateContentConfig(
        system_instruction=system_prompt,
        temperature=temperature,
        tools=tools_config,
    )

    contents = format_chat_contents(history)
    if not contents:
        contents = [
            types.Content(role="user", parts=[types.Part.from_text(text=user_query)])
        ]

    steps: list[AgentStep] = []
    retrieved_chunks: list[dict[str, Any]] = []
    final_answer = ""
    target_model = model or get_gemini_model()

    try:
        for _ in range(MAX_AGENT_STEPS):
            response = active_client.models.generate_content(
                model=target_model,
                contents=contents,
                config=config,
            )

            function_calls = getattr(response, "function_calls", None) or []
            if not function_calls:
                final_answer = (getattr(response, "text", None) or "").strip()
                break

            # Append model turn (including function_call parts) to conversation.
            candidates = getattr(response, "candidates", None) or []
            if candidates and candidates[0].content is not None:
                contents.append(candidates[0].content)

            function_response_parts: list[types.Part] = []
            for call in function_calls:
                call_name = call.name
                call_args = dict(call.args or {})

                t0 = time.perf_counter()
                display_name, tool_result = _execute_tool(
                    tool_name=call_name,
                    arguments=call_args,
                    knowledge_base=knowledge_base,
                    user_question=user_query,
                )
                duration_ms = int((time.perf_counter() - t0) * 1000)

                status = "complete" if tool_result.get("success", False) else "error"
                summary = (
                    tool_result.get("summary")
                    or tool_result.get("error")
                    or f"Executed {display_name}."
                )
                steps.append(
                    AgentStep(
                        tool_name=call_name,
                        display_name=display_name,
                        arguments=call_args,
                        summary=summary,
                        result=tool_result,
                        status=status,
                        duration_ms=duration_ms,
                    )
                )

                if call_name == "search_documents" and tool_result.get("chunks"):
                    retrieved_chunks.extend(tool_result["chunks"])

                # Send a clean JSON-serializable payload back to Gemini.
                response_payload = {
                    k: v
                    for k, v in tool_result.items()
                    if k != "analysis_prompt"
                }
                function_response_parts.append(
                    types.Part.from_function_response(
                        name=call_name,
                        response=response_payload,
                    )
                )

            contents.append(
                types.Content(role="user", parts=function_response_parts)
            )
        else:
            # Reached MAX_AGENT_STEPS without a final text response; ask for summary.
            followup = active_client.models.generate_content(
                model=target_model,
                contents=contents,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    temperature=temperature,
                ),
            )
            final_answer = (getattr(followup, "text", None) or "").strip()

    except LLMServiceError:
        raise
    except (genai_errors.APIError, Exception) as exc:
        raise LLMServiceError(format_api_error(exc)) from exc

    if not final_answer:
        if steps:
            final_answer = "\n\n".join(s.summary for s in steps)
        else:
            raise LLMServiceError(
                "Gemini returned an empty response. Please try rephrasing your question."
            )

    tools_used = list(dict.fromkeys(step.display_name for step in steps))
    primary_tool = tools_used[0] if tools_used else "Gemini LLM"
    source_type = _determine_source_type(steps, final_answer)
    elapsed = time.perf_counter() - start_time

    return AgentResponse(
        answer=final_answer,
        primary_tool=primary_tool,
        tools_used=tools_used or ["Gemini LLM"],
        source_type=source_type,
        steps=steps,
        retrieved_chunks=retrieved_chunks,
        elapsed_seconds=elapsed,
    )
