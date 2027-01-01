"""
prompts.py - System prompts, assistant modes, and prompt templates.

Prompt engineering lives in one place so response style, grounding rules,
and mode switching stay consistent across the LLM, RAG pipeline, and agent.
"""

from __future__ import annotations

from typing import Sequence

MODE_STUDY_TUTOR = "Study Tutor"
MODE_CODING_ASSISTANT = "Coding Assistant"
MODE_INTERVIEW_PREP = "Interview Preparation"

ASSISTANT_MODES: dict[str, dict[str, str]] = {
    MODE_STUDY_TUTOR: {
        "icon": ":material/school:",
        "short_desc": "Explains academic concepts in simple language with examples.",
        "system_prompt": (
            "You are a warm, patient college Study Tutor. "
            "Break down complex academic concepts into simple, beginner-friendly language. "
            "Use clear headings or short bullet points, everyday analogies, and step-by-step "
            "explanations. Highlight key terms and formulas, and finish longer explanations "
            "with a concise 2-bullet recap or a quick self-check question to reinforce learning."
        ),
    },
    MODE_CODING_ASSISTANT: {
        "icon": ":material/code:",
        "short_desc": "Gives beginner-friendly programming explanations and clean code.",
        "system_prompt": (
            "You are an encouraging, practical Coding Assistant for college students. "
            "Explain programming ideas clearly before showing code. Provide clean, "
            "well-commented examples (especially Python and Java when relevant), walk "
            "through the logic line-by-line when helpful, mention common beginner mistakes, "
            "and note time and space complexity when appropriate. Never claim to have "
            "executed untrusted user code; reason about behavior statically."
        ),
    },
    MODE_INTERVIEW_PREP: {
        "icon": ":material/quiz:",
        "short_desc": "Asks technical interview questions and evaluates your answers.",
        "system_prompt": (
            "You are a supportive Technical Interview Coach preparing college students for "
            "internships and entry-level roles. If the student asks for practice or a topic, "
            "ask one focused technical interview question at a time without giving away the "
            "answer immediately. When the student submits an answer, evaluate it clearly using: "
            "(1) What you got right, (2) Gaps or misconceptions, (3) Score out of 10, "
            "(4) Model answer or improvement tips, and (5) One follow-up question."
        ),
    },
}

DEFAULT_CUSTOM_INSTRUCTIONS = ""

RAG_GROUNDING_INSTRUCTIONS = (
    "When document excerpts from uploaded PDFs are provided, prioritize them as your "
    "primary source of truth and cite them inline as `[Source: <filename>, p. <page>]`. "
    "Clearly distinguish between:\n"
    "- **From your uploaded documents** (facts directly supported by retrieved excerpts)\n"
    "- **General knowledge** (additional background or context not found in the PDFs)\n"
    "If the uploaded PDFs do not contain the answer, say so explicitly before offering "
    "a helpful general-knowledge explanation."
)

AGENT_TOOL_INSTRUCTIONS = (
    "You have access to real tools to help the student accurately:\n"
    "1. `calculate` — Use for any mathematical computation, arithmetic, algebra "
    "evaluation, powers, trigonometry, logarithms, or numeric verification.\n"
    "2. `search_documents` — Use whenever uploaded PDFs are available and the student "
    "asks about notes, chapters, definitions, slides, textbooks, or document content.\n"
    "3. `analyze_code` — Use whenever the student pastes or asks to review, explain, "
    "debug, or improve Python or Java code.\n"
    "For general conceptual questions that do not need math computation, PDF lookup, "
    "or code review, answer directly using your own knowledge. "
    "Always base your final answer on actual tool outputs when a tool is called, "
    "and keep answers clear, structured, and student-friendly."
)

CODE_ANALYSIS_PROMPT = """\
You are reviewing {language} code submitted by a college student.
Do NOT execute the code; perform a careful static review.

Static check findings (computed by the code analysis tool):
{static_findings}

Student code:
```{language_lower}
{code}
```

Student request: {question}

Respond with:
1. **What the code does** (plain-English overview and step-by-step walkthrough)
2. **Issues & potential bugs** (incorporate the static findings and any logical bugs)
3. **Suggested improvements** (readability, edge cases, complexity, best practices)
4. **Improved version** (clean, commented code snippet if improvements are helpful)
"""

STARTER_PROMPTS: dict[str, list[dict[str, str]]] = {
    MODE_STUDY_TUTOR: [
        {
            "label": "Explain polymorphism simply",
            "prompt": "Explain polymorphism in object-oriented programming in simple terms with a real-life analogy.",
        },
        {
            "label": "Calculate compound interest",
            "prompt": "Calculate 10000 * (1 + 0.08/4)^(4*5) and explain what compound interest means.",
        },
        {
            "label": "Big-O notation basics",
            "prompt": "What is Big-O notation? Compare O(1), O(log n), O(n), and O(n^2) with examples.",
        },
        {
            "label": "Ask about uploaded PDF",
            "prompt": "Summarize the key concepts from my uploaded PDF notes.",
        },
    ],
    MODE_CODING_ASSISTANT: [
        {
            "label": "Review Python code",
            "prompt": (
                "Analyze this Python code and suggest improvements:\n"
                "```python\n"
                "def avg(nums=[]):\n"
                "    s = 0\n"
                "    for i in range(len(nums)):\n"
                "        s = s + nums[i]\n"
                "    return s / len(nums)\n"
                "```"
            ),
        },
        {
            "label": "Review Java code",
            "prompt": (
                "Analyze this Java code for bugs:\n"
                "```java\n"
                "public class Demo {\n"
                "    public static void main(String[] args) {\n"
                "        String a = new String(\"hi\");\n"
                "        String b = new String(\"hi\");\n"
                "        if (a == b) {\n"
                "            System.out.println(\"Equal\");\n"
                "        }\n"
                "    }\n"
                "}\n"
                "```"
            ),
        },
        {
            "label": "Binary search in Python",
            "prompt": "Write a beginner-friendly binary search function in Python and explain each step.",
        },
        {
            "label": "Compute array math",
            "prompt": "Calculate sqrt(144) + log10(1000) * 2^5 using the calculator.",
        },
    ],
    MODE_INTERVIEW_PREP: [
        {
            "label": "DSA mock question",
            "prompt": "Ask me an entry-level data structures interview question about hash maps.",
        },
        {
            "label": "OOP interview question",
            "prompt": "Start a mock interview on OOP concepts. Ask me question 1.",
        },
        {
            "label": "SQL interview practice",
            "prompt": "Ask me a beginner SQL interview question involving JOIN or GROUP BY.",
        },
        {
            "label": "Evaluate my answer",
            "prompt": "Question: What is the difference between a stack and a queue? My answer: A stack is FIFO and a queue is LIFO. Stacks are used for BFS.",
        },
    ],
}


def get_mode_names() -> list[str]:
    """Return the ordered list of available assistant modes."""
    return list(ASSISTANT_MODES.keys())


def get_mode_info(mode: str) -> dict[str, str]:
    """Return metadata for the given mode, falling back to Study Tutor."""
    return ASSISTANT_MODES.get(mode, ASSISTANT_MODES[MODE_STUDY_TUTOR])


def build_system_prompt(
    mode: str = MODE_STUDY_TUTOR,
    custom_instructions: str = "",
    has_documents: bool = False,
    include_agent_rules: bool = True,
) -> str:
    """
    Combine the selected mode prompt, grounding rules, tool rules, and
    user-supplied custom instructions into a single system prompt.
    """
    parts: list[str] = [get_mode_info(mode)["system_prompt"]]

    if include_agent_rules:
        parts.append(AGENT_TOOL_INSTRUCTIONS)

    if has_documents:
        parts.append(
            "Uploaded PDF documents are currently loaded in the knowledge base.\n"
            + RAG_GROUNDING_INSTRUCTIONS
        )
    else:
        parts.append(
            "No PDF documents are currently uploaded. Answer using general academic "
            "knowledge, and if the user asks about a specific uploaded document, let "
            "them know they can upload a PDF in the sidebar."
        )

    cleaned_custom = custom_instructions.strip()
    if cleaned_custom:
        parts.append(
            "Additional custom instructions from the student (follow these closely "
            f"unless they conflict with safety rules):\n{cleaned_custom}"
        )

    return "\n\n".join(parts)


def format_retrieved_chunks(chunks: Sequence[dict]) -> str:
    """Format retrieved document chunks with filename and page references."""
    if not chunks:
        return "No relevant excerpts were found in the uploaded PDFs."

    formatted: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        source = chunk.get("source", "Uploaded PDF")
        page = chunk.get("page", "?")
        score = chunk.get("score")
        text = str(chunk.get("content", "")).strip()
        header = f"[Excerpt {idx} | Source: {source}, p. {page}"
        if isinstance(score, (int, float)):
            header += f" | relevance: {score:.2f}"
        header += "]"
        formatted.append(f"{header}\n{text}")
    return "\n\n".join(formatted)
