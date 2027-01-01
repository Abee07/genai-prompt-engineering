"""
tools.py - Real, safe tools for the AI Study & Coding Assistant agent.

Includes:
1. Calculator Tool (`calculate_expression`) - Safe AST-based math evaluator (NO eval).
2. Document Search Tool (`search_documents`) - Searches uploaded PDF chunks in FAISS.
3. Code Analysis Tool (`analyze_code`) - Static Python/Java analyzer (NO code execution).
"""

from __future__ import annotations

import ast
import math
import operator
import re
from typing import Any, Callable

from config import MAX_CODE_CHARS, TOP_K_CHUNKS
from prompts import CODE_ANALYSIS_PROMPT, format_retrieved_chunks

# ---------------------------------------------------------------------------
# 1. Safe AST-based Calculator Tool (NO unrestricted eval)
# ---------------------------------------------------------------------------

_MAX_EXPRESSION_LENGTH = 300
_MAX_EXPONENT = 1000
_MAX_FACTORIAL = 1000

_BINARY_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}

_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}

_SAFE_CONSTANTS: dict[str, float] = {
    "pi": math.pi,
    "e": math.e,
    "tau": math.tau,
}


def _safe_factorial(n: float) -> int:
    if not float(n).is_integer() or n < 0:
        raise ValueError("factorial() requires a non-negative integer.")
    if n > _MAX_FACTORIAL:
        raise ValueError(f"factorial() input is too large (max {_MAX_FACTORIAL}).")
    return math.factorial(int(n))


def _safe_pow(base: float, exp: float) -> float:
    if abs(exp) > _MAX_EXPONENT:
        raise ValueError(f"Exponent magnitude exceeds safety limit ({_MAX_EXPONENT}).")
    result = operator.pow(base, exp)
    if isinstance(result, complex):
        raise ValueError("Complex numbers are not supported by this calculator.")
    return result


_SAFE_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": lambda *args: sum(args),
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "log": math.log,
    "log10": math.log10,
    "log2": math.log2,
    "exp": math.exp,
    "ceil": math.ceil,
    "floor": math.floor,
    "degrees": math.degrees,
    "radians": math.radians,
    "factorial": _safe_factorial,
    "gcd": lambda a, b: math.gcd(int(a), int(b)),
    "lcm": lambda a, b: math.lcm(int(a), int(b)),
    "pow": _safe_pow,
}


def _normalize_math_expression(expression: str) -> str:
    """Clean common student math notation into valid Python AST syntax."""
    expr = expression.strip()
    expr = expr.replace("×", "*").replace("÷", "/").replace("−", "-")
    expr = expr.replace("^", "**")
    expr = expr.replace("√", "sqrt")
    return expr


def _eval_ast_node(node: ast.AST) -> float | int:
    """Recursively evaluate a strictly whitelisted AST node."""
    if isinstance(node, ast.Expression):
        return _eval_ast_node(node.body)

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError(f"Unsupported constant: {node.value!r}")
        return node.value

    if isinstance(node, ast.Name):
        if node.id in _SAFE_CONSTANTS:
            return _SAFE_CONSTANTS[node.id]
        raise ValueError(
            f"Unknown symbol {node.id!r}. Allowed constants: {', '.join(sorted(_SAFE_CONSTANTS))}."
        )

    if isinstance(node, ast.UnaryOp):
        op_fn = _UNARY_OPS.get(type(node.op))
        if op_fn is None:
            raise ValueError(f"Unsupported unary operator: {type(node.op).__name__}")
        return op_fn(_eval_ast_node(node.operand))

    if isinstance(node, ast.BinOp):
        op_type = type(node.op)
        if op_type not in _BINARY_OPS:
            raise ValueError(f"Unsupported operator: {op_type.__name__}")
        left = _eval_ast_node(node.left)
        right = _eval_ast_node(node.right)
        if op_type is ast.Pow:
            return _safe_pow(left, right)
        if op_type in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise ValueError("Division or modulo by zero is undefined.")
        result = _BINARY_OPS[op_type](left, right)
        if isinstance(result, complex):
            raise ValueError("Complex results are not supported.")
        return result

    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name):
            raise ValueError("Only direct calls to safe math functions are allowed.")
        fn_name = node.func.id
        fn = _SAFE_FUNCTIONS.get(fn_name)
        if fn is None:
            raise ValueError(
                f"Function {fn_name!r} is not allowed. "
                f"Try one of: {', '.join(sorted(_SAFE_FUNCTIONS))}."
            )
        if node.keywords:
            raise ValueError("Keyword arguments are not supported in calculator expressions.")
        args = [_eval_ast_node(arg) for arg in node.args]
        result = fn(*args)
        if isinstance(result, complex):
            raise ValueError("Complex results are not supported.")
        return result

    raise ValueError(f"Disallowed expression syntax: {type(node).__name__}")


def _format_number(value: float | int) -> str:
    """Format numeric output cleanly without noisy trailing zeros."""
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    if not math.isfinite(value):
        return str(value)
    if value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    return f"{value:.10g}"


def calculate_expression(expression: str) -> dict[str, Any]:
    """
    Safely evaluate a mathematical expression using Python's AST module.

    Never uses `eval()` or `exec()`.
    """
    if not expression or not expression.strip():
        return {
            "success": False,
            "tool": "Calculator",
            "expression": expression,
            "error": "Please enter a mathematical expression to calculate.",
        }

    cleaned = _normalize_math_expression(expression)
    if len(cleaned) > _MAX_EXPRESSION_LENGTH:
        return {
            "success": False,
            "tool": "Calculator",
            "expression": expression,
            "error": f"Expression is too long (max {_MAX_EXPRESSION_LENGTH} characters).",
        }

    try:
        tree = ast.parse(cleaned, mode="eval")
        value = _eval_ast_node(tree)
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Result overflowed or is not a finite number.")
        formatted = _format_number(value)
        return {
            "success": True,
            "tool": "Calculator",
            "expression": expression.strip(),
            "normalized": cleaned,
            "result": value,
            "formatted_result": formatted,
            "summary": f"{expression.strip()} = {formatted}",
        }
    except SyntaxError as exc:
        return {
            "success": False,
            "tool": "Calculator",
            "expression": expression.strip(),
            "error": f"Invalid math syntax: {exc.msg}",
        }
    except (ValueError, OverflowError, ZeroDivisionError, TypeError) as exc:
        return {
            "success": False,
            "tool": "Calculator",
            "expression": expression.strip(),
            "error": str(exc),
        }


# ---------------------------------------------------------------------------
# 2. Document Search Tool (FAISS RAG Retrieval)
# ---------------------------------------------------------------------------


def search_documents(
    query: str,
    knowledge_base: Any,
    top_k: int = TOP_K_CHUNKS,
) -> dict[str, Any]:
    """Search the uploaded PDF vector store and return matching excerpts."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return {
            "success": False,
            "tool": "Document Search",
            "query": query,
            "chunks": [],
            "formatted_context": "",
            "error": "Search query cannot be empty.",
        }

    if knowledge_base is None or not knowledge_base.has_documents():
        return {
            "success": True,
            "tool": "Document Search",
            "query": cleaned_query,
            "found": False,
            "chunks": [],
            "formatted_context": "No PDF documents are currently uploaded.",
            "summary": "No uploaded PDF documents to search yet.",
        }

    try:
        chunks = knowledge_base.search(cleaned_query, k=top_k)
        if not chunks:
            return {
                "success": True,
                "tool": "Document Search",
                "query": cleaned_query,
                "found": False,
                "chunks": [],
                "formatted_context": "No relevant excerpts were found in the uploaded PDFs.",
                "summary": "Searched uploaded PDFs, but no matching excerpts were found.",
            }

        sources = sorted({f"{c['source']} (p. {c['page']})" for c in chunks})
        return {
            "success": True,
            "tool": "Document Search",
            "query": cleaned_query,
            "found": True,
            "chunks": chunks,
            "sources": sources,
            "formatted_context": format_retrieved_chunks(chunks),
            "summary": f"Found {len(chunks)} relevant excerpt(s) from: {', '.join(sources)}.",
        }
    except Exception as exc:
        return {
            "success": False,
            "tool": "Document Search",
            "query": cleaned_query,
            "chunks": [],
            "formatted_context": "",
            "error": str(exc),
        }


# ---------------------------------------------------------------------------
# 3. Static Code Analysis Tool (Python & Java — NO execution!)
# ---------------------------------------------------------------------------


def detect_code_language(code: str, requested_language: str = "auto") -> str:
    """Detect whether a snippet is Python or Java using static clues."""
    req = (requested_language or "auto").strip().lower()
    if req in ("python", "py"):
        return "Python"
    if req in ("java",):
        return "Java"

    java_signals = [
        r"\bpublic\s+class\b",
        r"\bSystem\.out\.print",
        r"\bpublic\s+static\s+void\s+main\b",
        r"\bprivate\s+\w+\s+\w+\s*[;=]",
        r"\bnew\s+[A-Z]\w*\s*\(",
        r"\bString\[\]\s+\w+",
    ]
    python_signals = [
        r"^\s*def\s+\w+\s*\(",
        r"^\s*import\s+\w+",
        r"^\s*from\s+\w+\s+import\s+",
        r"\belif\b",
        r"^\s*class\s+\w+.*:\s*$",
        r"\bprint\s*\(",
    ]

    java_score = sum(1 for pat in java_signals if re.search(pat, code, re.MULTILINE))
    python_score = sum(1 for pat in python_signals if re.search(pat, code, re.MULTILINE))

    if java_score > python_score:
        return "Java"
    return "Python"


def _analyze_python_static(code: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Perform safe static AST analysis on Python code (never executes it)."""
    issues: list[dict[str, Any]] = []
    lines = code.splitlines()
    stats: dict[str, Any] = {
        "lines": len(lines),
        "functions": 0,
        "classes": 0,
        "loops": 0,
        "imports": 0,
        "syntax_valid": True,
    }

    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        stats["syntax_valid"] = False
        issues.append(
            {
                "severity": "error",
                "line": exc.lineno or 0,
                "message": f"SyntaxError: {exc.msg}",
                "suggestion": "Fix the syntax issue on this line (check colons, quotes, indentation, or parentheses).",
            }
        )
        return issues, stats

    imported_names: dict[str, int] = {}
    used_names: set[str] = set()

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stats["functions"] += 1
            # Mutable default arguments
            all_defaults = list(node.args.defaults) + [
                d for d in node.args.kw_defaults if d is not None
            ]
            for default in all_defaults:
                if isinstance(default, (ast.List, ast.Dict, ast.Set)):
                    issues.append(
                        {
                            "severity": "warning",
                            "line": node.lineno,
                            "message": f"Mutable default argument in function `{node.name}`.",
                            "suggestion": "Default to `None` and initialize the list/dict/set inside the function body.",
                        }
                    )
            if not ast.get_docstring(node):
                issues.append(
                    {
                        "severity": "info",
                        "line": node.lineno,
                        "message": f"Function `{node.name}` has no docstring.",
                        "suggestion": "Add a short docstring describing parameters and return value.",
                    }
                )

        elif isinstance(node, ast.ClassDef):
            stats["classes"] += 1

        elif isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            stats["loops"] += 1

        elif isinstance(node, ast.Import):
            stats["imports"] += len(node.names)
            for alias in node.names:
                name = alias.asname or alias.name.split(".")[0]
                imported_names[name] = node.lineno

        elif isinstance(node, ast.ImportFrom):
            stats["imports"] += len(node.names)
            for alias in node.names:
                if alias.name != "*":
                    name = alias.asname or alias.name
                    imported_names[name] = node.lineno

        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            used_names.add(node.id)

        elif isinstance(node, ast.ExceptHandler):
            if node.type is None:
                issues.append(
                    {
                        "severity": "warning",
                        "line": node.lineno,
                        "message": "Bare `except:` clause catches system exits and hides bugs.",
                        "suggestion": "Catch a specific exception type such as `except ValueError:`.",
                    }
                )

        elif isinstance(node, ast.Compare):
            for op, comparator in zip(node.ops, node.comparators):
                if isinstance(op, (ast.Eq, ast.NotEq)) and isinstance(comparator, ast.Constant):
                    if comparator.value in (None, True, False):
                        issues.append(
                            {
                                "severity": "warning",
                                "line": node.lineno,
                                "message": f"Comparison to `{comparator.value!r}` uses `==`/`!=`.",
                                "suggestion": "Use `is` / `is not` when comparing with `None`, or simplify boolean checks.",
                            }
                        )

        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)):
            if isinstance(node.right, ast.Constant) and node.right.value == 0:
                issues.append(
                    {
                        "severity": "error",
                        "line": node.lineno,
                        "message": "Direct division or modulo by literal zero (`0`).",
                        "suggestion": "Guard against zero divisors to prevent `ZeroDivisionError`.",
                    }
                )

        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("eval", "exec"):
                issues.append(
                    {
                        "severity": "warning",
                        "line": node.lineno,
                        "message": f"Unsafe use of `{node.func.id}()` detected.",
                        "suggestion": "Avoid dynamic code execution; use `ast.literal_eval` or an explicit parser.",
                    }
                )
            if (
                isinstance(node.func, ast.Name)
                and node.func.id == "range"
                and len(node.args) == 1
                and isinstance(node.args[0], ast.Call)
                and isinstance(node.args[0].func, ast.Name)
                and node.args[0].func.id == "len"
            ):
                issues.append(
                    {
                        "severity": "info",
                        "line": node.lineno,
                        "message": "Loop uses `range(len(...))` pattern.",
                        "suggestion": "Consider iterating directly over items or using `enumerate()` for cleaner Python.",
                    }
                )

    for imp_name, lineno in imported_names.items():
        if imp_name not in used_names:
            issues.append(
                {
                    "severity": "info",
                    "line": lineno,
                    "message": f"Imported name `{imp_name}` appears unused.",
                    "suggestion": "Remove unused imports to keep code clean.",
                }
            )

    return issues, stats


def _check_balanced_delimiters(code: str) -> list[dict[str, Any]]:
    """Check balanced (), {}, [] ignoring string literals and simple comments."""
    pairs = {")": "(", "}": "{", "]": "["}
    stack: list[tuple[str, int]] = []
    issues: list[dict[str, Any]] = []
    in_string: str | None = None
    in_block_comment = False
    line_num = 1
    i = 0

    while i < len(code):
        ch = code[i]
        nxt = code[i + 1] if i + 1 < len(code) else ""

        if ch == "\n":
            line_num += 1
            i += 1
            continue

        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue

        if in_string:
            if ch == "\\":
                i += 2
                continue
            if ch == in_string:
                in_string = None
            i += 1
            continue

        if ch == "/" and nxt == "/":
            newline = code.find("\n", i)
            if newline == -1:
                break
            i = newline
            continue

        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue

        if ch in ('"', "'"):
            in_string = ch
            i += 1
            continue

        if ch in "({[":
            stack.append((ch, line_num))
        elif ch in ")}]":
            if not stack or stack[-1][0] != pairs[ch]:
                issues.append(
                    {
                        "severity": "error",
                        "line": line_num,
                        "message": f"Unmatched closing delimiter `{ch}`.",
                        "suggestion": "Check opening and closing braces, brackets, and parentheses.",
                    }
                )
            else:
                stack.pop()
        i += 1

    for opening, lineno in stack:
        issues.append(
            {
                "severity": "error",
                "line": lineno,
                "message": f"Unclosed delimiter `{opening}`.",
                "suggestion": f"Add the matching closing delimiter for `{opening}`.",
            }
        )
    return issues


def _analyze_java_static(code: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Perform safe static heuristic analysis on Java code (never compiles/runs it)."""
    issues = _check_balanced_delimiters(code)
    lines = code.splitlines()
    classes = re.findall(r"\bclass\s+([A-Z]\w*)", code)
    loops = len(re.findall(r"\b(for|while|do)\s*\(", code))
    methods = len(
        re.findall(
            r"\b(?:public|private|protected|static|\s)+\w+(?:<[^>]+>)?\s+\w+\s*\([^;]*\)\s*\{",
            code,
        )
    )
    stats: dict[str, Any] = {
        "lines": len(lines),
        "classes": len(classes),
        "methods": methods,
        "loops": loops,
        "syntax_valid": not any(i["severity"] == "error" for i in issues),
    }

    for lineno, line in enumerate(lines, start=1):
        stripped = line.strip()
        if stripped.startswith("//") or stripped.startswith("/*") or stripped.startswith("*"):
            continue

        # Comparing String with == or !=
        if re.search(r'"[^"]*"\s*(==|!=)|(?:==|!=)\s*"[^"]*"', stripped):
            issues.append(
                {
                    "severity": "warning",
                    "line": lineno,
                    "message": "Comparing Strings with `==` or `!=` checks object reference, not content.",
                    "suggestion": "Use `.equals()` (e.g., `a.equals(b)`) to compare string values.",
                }
            )
        elif re.search(r"\bif\s*\(\s*\w+\s*(==|!=)\s*\w+\s*\)", stripped) and "String" in code:
            if not re.search(r"\b(int|long|double|float|char|boolean|null)\b", stripped):
                issues.append(
                    {
                        "severity": "info",
                        "line": lineno,
                        "message": "Potential reference equality check with `==` / `!=` while `String` variables exist.",
                        "suggestion": "If comparing `String` objects, use `.equals()` instead of `==`.",
                    }
                )

        # Empty catch block on one line
        if re.search(r"\bcatch\s*\([^)]*\)\s*\{\s*\}", stripped):
            issues.append(
                {
                    "severity": "warning",
                    "line": lineno,
                    "message": "Empty `catch` block silently swallows exceptions.",
                    "suggestion": "Log the error or handle it explicitly inside the catch block.",
                }
            )

        # Division by literal 0
        if re.search(r"[^/]/\s*0(?:\s*[;,\)])", stripped):
            issues.append(
                {
                    "severity": "error",
                    "line": lineno,
                    "message": "Possible division by literal zero (`0`).",
                    "suggestion": "Check that the divisor is non-zero before dividing.",
                }
            )

    if "new Scanner(" in code and ".close()" not in code and "try (" not in code:
        issues.append(
            {
                "severity": "info",
                "line": 0,
                "message": "`Scanner` resource is opened without calling `.close()` or using try-with-resources.",
                "suggestion": "Close the `Scanner` when done or use `try (Scanner sc = new Scanner(System.in))`.",
            }
        )

    if "public class " in code and "public static void main" not in code:
        issues.append(
            {
                "severity": "info",
                "line": 0,
                "message": "No `main(String[] args)` entry point detected.",
                "suggestion": "Fine for helper classes; add `public static void main(String[] args)` if meant to run standalone.",
            }
        )

    return issues, stats


def format_static_findings(issues: list[dict[str, Any]], stats: dict[str, Any]) -> str:
    """Render static analysis results as readable markdown bullets."""
    stat_line = ", ".join(f"{k.replace('_', ' ')}: {v}" for k, v in stats.items())
    if not issues:
        return f"Stats: {stat_line}\n- No common static issues detected!"

    lines = [f"Stats: {stat_line}"]
    for issue in issues:
        prefix = f"Line {issue['line']}" if issue.get("line") else "General"
        sev = issue["severity"].upper()
        lines.append(
            f"- [{sev}] {prefix}: {issue['message']} Tip: {issue['suggestion']}"
        )
    return "\n".join(lines)


def analyze_code(
    code: str,
    language: str = "auto",
    question: str = "Explain this code, identify common errors, and suggest improvements.",
) -> dict[str, Any]:
    """
    Statically analyze Python or Java code without executing it.

    Returns structured stats, issues, a formatted report, and a Gemini prompt.
    """
    if not code or not code.strip():
        return {
            "success": False,
            "tool": "Code Analysis",
            "error": "Please provide Python or Java code to analyze.",
        }

    if len(code) > MAX_CODE_CHARS:
        return {
            "success": False,
            "tool": "Code Analysis",
            "error": f"Code snippet is too large (max {MAX_CODE_CHARS:,} characters).",
        }

    detected_lang = detect_code_language(code, language)
    if detected_lang == "Java":
        issues, stats = _analyze_java_static(code)
    else:
        issues, stats = _analyze_python_static(code)

    findings_text = format_static_findings(issues, stats)
    prompt = CODE_ANALYSIS_PROMPT.format(
        language=detected_lang,
        language_lower=detected_lang.lower(),
        static_findings=findings_text,
        code=code.strip(),
        question=question.strip(),
    )

    return {
        "success": True,
        "tool": "Code Analysis",
        "language": detected_lang,
        "stats": stats,
        "issues": issues,
        "formatted_findings": findings_text,
        "analysis_prompt": prompt,
        "summary": (
            f"Statically analyzed {detected_lang} code ({stats['lines']} lines) — "
            f"found {len(issues)} finding(s)."
        ),
    }
