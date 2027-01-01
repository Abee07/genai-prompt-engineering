"""
app.py - Main Streamlit application for AI Study & Coding Assistant.

Run locally with:
    streamlit run app.py
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

import streamlit as st

import database as db
from agent import AgentResponse, run_agent
from config import (
    APP_NAME,
    APP_SHORT_NAME,
    APP_TAGLINE,
    LOGO_PATH,
    MAX_INPUT_CHARS,
    MAX_PDF_SIZE_MB,
    get_gemini_model,
    has_gemini_api_key,
)
from llm import LLMServiceError
from prompts import (
    MODE_STUDY_TUTOR,
    STARTER_PROMPTS,
    get_mode_info,
    get_mode_names,
)
from rag import PDFProcessingError, RAGError, VectorKnowledgeBase
from tools import analyze_code, calculate_expression, search_documents

# ---------------------------------------------------------------------------
# Page setup (must be the first Streamlit command)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=APP_NAME,
    page_icon=":material/school:",
    layout="wide",
    initial_sidebar_state="expanded",
)

if LOGO_PATH.is_file():
    st.logo(str(LOGO_PATH), size=56)

# Ensure SQLite tables and migrations are ready.
db.init_db()


# ---------------------------------------------------------------------------
# Helpers & cached resources
# ---------------------------------------------------------------------------
@st.cache_resource
def get_knowledge_base() -> VectorKnowledgeBase:
    """Return a shared persistent FAISS vector store instance."""
    return VectorKnowledgeBase()


def _format_timestamp(iso_ts: str | None) -> str:
    """Format an ISO-8601 UTC timestamp into a clean short readable string."""
    if not iso_ts:
        return ""
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        local_dt = dt.astimezone()
        return local_dt.strftime("%b %d, %I:%M %p")
    except ValueError:
        return iso_ts[:16]


def ensure_active_conversation() -> dict[str, Any]:
    """Guarantee that a valid active conversation always exists in SQLite."""
    conversations = db.get_conversations()
    active_id = st.session_state.get("active_conversation_id")
    valid_ids = {conv["id"] for conv in conversations}

    if active_id not in valid_ids:
        if conversations:
            active_id = conversations[0]["id"]
        else:
            active_id = db.create_conversation(
                title="New study chat",
                mode=MODE_STUDY_TUTOR,
                system_prompt="",
            )
        st.session_state.active_conversation_id = active_id

    active = db.get_conversation(active_id)
    if active is None:
        active_id = db.create_conversation(
            title="New study chat",
            mode=MODE_STUDY_TUTOR,
            system_prompt="",
        )
        st.session_state.active_conversation_id = active_id
        active = db.get_conversation(active_id)
    return active  # type: ignore[return-value]


def start_new_chat() -> None:
    """Create a fresh conversation inheriting the currently selected mode."""
    current_mode = st.session_state.get("last_selected_mode", MODE_STUDY_TUTOR)
    new_id = db.create_conversation(
        title="New study chat",
        mode=current_mode,
        system_prompt="",
    )
    st.session_state.active_conversation_id = new_id
    st.session_state.nav_page = "Chat"
    st.session_state.pop("renaming_conversation_id", None)


def clear_active_chat(conv_id: int) -> None:
    """Clear all messages in the active conversation."""
    db.clear_conversation_messages(conv_id)
    db.update_conversation_title(conv_id, "New study chat")
    st.toast("Chat messages cleared.", icon=":material/cleaning_services:")


def _render_tool_and_source_badges(
    tool_used: str | None,
    source_type: str | None,
) -> None:
    """Show transparent badges indicating tool selection and answer provenance."""
    badge_parts: list[str] = []

    if tool_used:
        tool_color = {
            "Calculator": "blue",
            "Document Search": "violet",
            "Code Analysis": "green",
            "Gemini LLM": "gray",
        }.get(tool_used, "blue")
        tool_icon = {
            "Calculator": ":material/calculate:",
            "Document Search": ":material/find_in_page:",
            "Code Analysis": ":material/bug_report:",
            "Gemini LLM": ":material/auto_awesome:",
        }.get(tool_used, ":material/build:")
        badge_parts.append(f":{tool_color}-badge[{tool_icon} Tool: {tool_used}]")

    if source_type == "document":
        badge_parts.append(":violet-badge[:material/description: From uploaded PDF]")
    elif source_type == "mixed":
        badge_parts.append(":violet-badge[:material/menu_book: PDF + General knowledge]")
    elif source_type == "tool":
        badge_parts.append(":blue-badge[:material/verified: Verified tool output]")
    elif source_type == "general":
        badge_parts.append(":gray-badge[:material/public: General knowledge]")

    if badge_parts:
        st.markdown(" ".join(badge_parts))


def _render_agent_steps_and_sources(metadata: dict[str, Any]) -> None:
    """Render collapsible agent execution steps and retrieved PDF excerpts."""
    steps = metadata.get("steps") or []
    chunks = metadata.get("retrieved_chunks") or []
    elapsed = metadata.get("elapsed_seconds")

    if steps:
        label = (
            f"Agent reasoning ({len(steps)} tool call{'s' if len(steps) != 1 else ''}"
            + (f" · {elapsed}s)" if elapsed is not None else ")")
        )
        with st.status(label, type="compact", state="complete"):
            for step in steps:
                step_title = f"{step.get('display_name', step.get('tool_name'))} ({step.get('duration_ms', 0)} ms)"
                step_state = "error" if step.get("status") == "error" else "complete"
                with st.status(step_title, type="step", state=step_state):
                    if step.get("summary"):
                        st.markdown(step["summary"])
                    if args := step.get("arguments"):
                        st.caption("Tool arguments")
                        st.json(args)

    if chunks:
        with st.expander(
            f"Retrieved document excerpts ({len(chunks)})",
            icon=":material/description:",
        ):
            for idx, chunk in enumerate(chunks, start=1):
                src = chunk.get("source", "Uploaded PDF")
                page = chunk.get("page", "?")
                score = chunk.get("score")
                header = f"**{idx}. {src}** — Page {page}"
                if isinstance(score, (int, float)):
                    header += f" (relevance {score:.2f})"
                st.markdown(header)
                excerpt = str(chunk.get("excerpt", "")).strip()
                if excerpt:
                    st.caption(excerpt + ("..." if len(excerpt) >= 450 else ""))
                if idx < len(chunks):
                    st.divider(gap="xsmall")


def _process_uploaded_pdfs(uploaded_files: list[Any], kb: VectorKnowledgeBase) -> None:
    """Index uploaded PDFs into FAISS and record metadata in SQLite."""
    if not has_gemini_api_key():
        st.error(
            "PDF indexing requires a valid `GEMINI_API_KEY` to generate Gemini embeddings. "
            "Add your key to `.env` and restart the app.",
            icon=":material/key:",
        )
        return

    with st.status(":shimmer[Processing PDF notes...]", expanded=True) as status:
        added_count = 0
        for uf in uploaded_files:
            try:
                file_bytes = uf.getvalue()
                result = kb.add_pdf(file_bytes, uf.name)
                if result.get("skipped"):
                    st.info(f"`{uf.name}` is already indexed.", icon=":material/info:")
                else:
                    db.record_document(
                        filename=result["filename"],
                        file_hash=result["file_hash"],
                        page_count=result["page_count"],
                        chunk_count=result["chunk_count"],
                    )
                    st.success(
                        f"Indexed `{result['filename']}` — {result['page_count']} page(s), "
                        f"{result['chunk_count']} chunk(s).",
                        icon=":material/check_circle:",
                    )
                    added_count += 1
            except (PDFProcessingError, RAGError) as err:
                st.error(str(err), icon=":material/error:")
            except Exception as exc:
                st.error(f"Unexpected error reading `{uf.name}`: {exc}", icon=":material/error:")

        if added_count:
            status.update(
                label=f"Indexed {added_count} new PDF(s) into FAISS",
                state="complete",
                expanded=False,
            )
            st.toast("PDF notes ready for Q&A!", icon=":material/description:")
        else:
            status.update(label="Finished checking PDFs", state="complete", expanded=False)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar(active_conversation: dict[str, Any], kb: VectorKnowledgeBase) -> tuple[str, str]:
    """Render sidebar navigation, controls, PDF uploader, and chat history."""
    active_id = active_conversation["id"]
    api_ready = has_gemini_api_key()

    with st.sidebar:
        st.markdown(f"### {APP_SHORT_NAME}")
        if api_ready:
            st.badge(f"Gemini connected · {get_gemini_model()}", icon=":material/check_circle:", color="green")
        else:
            st.badge("API key needed", icon=":material/warning:", color="orange")

        st.space("xsmall")

        # Navigation
        nav_page = st.segmented_control(
            "Navigation",
            options=["Chat", "Documents", "Tools"],
            default=st.session_state.get("nav_page", "Chat"),
            key="nav_page",
            width="stretch",
            label_visibility="collapsed",
        ) or "Chat"

        # Primary chat actions
        col_new, col_clear = st.columns(2, gap="small")
        with col_new:
            st.button(
                "New chat",
                icon=":material/add_comment:",
                type="primary",
                width="stretch",
                on_click=start_new_chat,
                key="btn_new_chat",
            )
        with col_clear:
            st.button(
                "Clear",
                icon=":material/cleaning_services:",
                width="stretch",
                on_click=clear_active_chat,
                args=(active_id,),
                key=f"btn_clear_chat_{active_id}",
                help="Clear all messages in the current conversation",
            )

        # ---- Custom Instructions ----
        with st.expander("Custom instructions", icon=":material/tune:", expanded=False):
            st.caption(
                "Guide how the AI responds (for example: tone, exam level, language, or format)."
            )
            instructions_key = f"custom_instructions_{active_id}"
            instructions_text = st.text_area(
                "Custom AI instructions",
                value=active_conversation.get("system_prompt", ""),
                height=115,
                key=instructions_key,
                label_visibility="collapsed",
                placeholder="Example: Use simple analogies and show step-by-step exam tips.",
            )
            col_save_p, col_reset_p = st.columns(2, gap="small")
            with col_save_p:
                if st.button(
                    "Save",
                    icon=":material/save:",
                    key=f"save_prompt_{active_id}",
                    width="stretch",
                ):
                    db.update_conversation_prompt(active_id, instructions_text)
                    st.toast("Custom instructions saved!", icon=":material/check:")
            with col_reset_p:
                if st.button(
                    "Reset",
                    icon=":material/restart_alt:",
                    key=f"reset_prompt_{active_id}",
                    width="stretch",
                ):
                    db.update_conversation_prompt(active_id, "")
                    st.session_state[instructions_key] = ""
                    st.toast("Custom instructions cleared.", icon=":material/check:")
                    st.rerun()

        # ---- Quick PDF Upload (RAG) ----
        indexed_docs = db.get_documents()
        if not indexed_docs and kb.has_documents():
            indexed_docs = kb.list_documents()

        with st.expander(
            f"Upload PDF notes ({len(indexed_docs)})",
            icon=":material/upload_file:",
            expanded=False,
        ):
            st.caption(f"Upload lecture notes or textbooks (PDF, max {MAX_PDF_SIZE_MB} MB).")
            uploaded = st.file_uploader(
                "Upload PDF files",
                type=["pdf"],
                accept_multiple_files=True,
                key="sidebar_pdf_uploader",
                label_visibility="collapsed",
            )
            if uploaded and st.button(
                "Index uploaded PDFs",
                icon=":material/database:",
                type="primary",
                width="stretch",
                key="btn_index_sidebar_pdfs",
            ):
                _process_uploaded_pdfs(uploaded, kb)
                st.rerun()

            if indexed_docs:
                for doc in indexed_docs[:4]:
                    st.caption(
                        f":material/description: **{doc['filename']}** — "
                        f"{doc.get('page_count', '?')}p · {doc.get('chunk_count', '?')} chunks"
                    )

        # ---- Conversation History ----
        st.caption("CONVERSATION HISTORY")
        conversations = db.get_conversations()
        renaming_id = st.session_state.get("renaming_conversation_id")

        with st.container(gap=None):
            for conv in conversations:
                is_active = conv["id"] == active_id
                col_title, col_edit, col_del = st.columns(
                    [4.2, 1.0, 1.0],
                    gap="small",
                    vertical_alignment="center",
                )
                with col_title:
                    title_label = conv["title"]
                    if is_active:
                        title_label = f"**{title_label}**"
                    if st.button(
                        title_label,
                        key=f"select_chat_{conv['id']}",
                        type="tertiary",
                        wrap=False,
                        width="stretch",
                        help=f"{conv['title']} ({conv.get('mode', MODE_STUDY_TUTOR)})",
                    ):
                        st.session_state.active_conversation_id = conv["id"]
                        st.session_state.nav_page = "Chat"
                        st.rerun()
                with col_edit:
                    if st.button(
                        "",
                        icon=":material/edit:",
                        key=f"rename_chat_{conv['id']}",
                        type="tertiary",
                        help="Rename conversation",
                    ):
                        st.session_state.renaming_conversation_id = conv["id"]
                        st.rerun()
                with col_del:
                    if st.button(
                        "",
                        icon=":material/delete:",
                        key=f"delete_chat_{conv['id']}",
                        type="tertiary",
                        help="Delete conversation",
                    ):
                        db.delete_conversation(conv["id"])
                        if is_active:
                            st.session_state.pop("active_conversation_id", None)
                        if renaming_id == conv["id"]:
                            st.session_state.pop("renaming_conversation_id", None)
                        st.rerun()

                if renaming_id == conv["id"]:
                    new_name = st.text_input(
                        "New conversation title",
                        value=conv["title"],
                        key=f"rename_input_{conv['id']}",
                        label_visibility="collapsed",
                    )
                    rc1, rc2 = st.columns(2, gap="small")
                    with rc1:
                        if st.button(
                            "Save",
                            key=f"save_rename_{conv['id']}",
                            type="primary",
                            width="stretch",
                        ):
                            if new_name.strip():
                                db.update_conversation_title(conv["id"], new_name.strip())
                            st.session_state.pop("renaming_conversation_id", None)
                            st.rerun()
                    with rc2:
                        if st.button(
                            "Cancel",
                            key=f"cancel_rename_{conv['id']}",
                            width="stretch",
                        ):
                            st.session_state.pop("renaming_conversation_id", None)
                            st.rerun()

    return nav_page, instructions_text


# ---------------------------------------------------------------------------
# Main Views
# ---------------------------------------------------------------------------
def render_api_setup_notice() -> None:
    """Display clear setup instructions when GEMINI_API_KEY is not configured."""
    with st.container(border=True):
        st.warning(
            "Add `GEMINI_API_KEY` to a `.env` file in the project root (see `.env.example`) "
            "and restart Streamlit to enable Gemini chat, PDF embeddings, and AI agent routing.",
            title="Gemini API key not configured",
            icon=":material/key:",
        )
        st.caption(
            "You can still use the **Tools** tab offline right now to test the safe AST "
            "Calculator and the static Python/Java Code Analyzer, and manage conversation history."
        )


def render_chat_view(
    active_conversation: dict[str, Any],
    custom_instructions: str,
    kb: VectorKnowledgeBase,
) -> None:
    """Render the main AI Study & Coding Assistant conversational interface."""
    active_id = active_conversation["id"]
    api_ready = has_gemini_api_key()
    docs_count = len(db.get_documents())

    # Header bar
    head_left, head_right = st.columns([4.8, 1.4], vertical_alignment="center")
    with head_left:
        st.title(APP_NAME, icon=":material/school:")
    with head_right:
        with st.container(horizontal=True, horizontal_alignment="right"):
            st.badge(
                f"{docs_count} PDF{'s' if docs_count != 1 else ''}",
                icon=":material/description:",
                color="violet" if docs_count else "gray",
            )
            st.badge("Agent ready" if api_ready else "Offline tools", color="blue" if api_ready else "orange")
    st.caption(APP_TAGLINE)

    # Assistant mode switcher (full row so no option label clips on narrow viewports)
    modes = get_mode_names()
    saved_mode = active_conversation.get("mode", MODE_STUDY_TUTOR)
    if saved_mode not in modes:
        saved_mode = MODE_STUDY_TUTOR

    selected_mode = st.segmented_control(
        "Assistant mode",
        options=modes,
        default=saved_mode,
        format_func=lambda m: f"{get_mode_info(m)['icon']} {m}",
        key=f"mode_selector_{active_id}",
        width="content",
    ) or saved_mode
    st.caption(get_mode_info(selected_mode)["short_desc"])

    if selected_mode != saved_mode:
        db.update_conversation_mode(active_id, selected_mode)
    st.session_state.last_selected_mode = selected_mode

    if not api_ready:
        render_api_setup_notice()

    # Message history (loaded from SQLite as single source of truth)
    messages = db.get_messages(active_id)
    clicked_prompt: str | None = None
    suggestions_slot = st.empty()

    if not messages:
        with suggestions_slot.container(border=True):
            st.markdown(f"**Try asking in {selected_mode} mode:**")
            starters = STARTER_PROMPTS.get(selected_mode, [])
            cols = st.columns(2, gap="small")
            for idx, item in enumerate(starters):
                with cols[idx % 2]:
                    if st.button(
                        item["label"],
                        key=f"starter_{active_id}_{idx}",
                        width="stretch",
                    ):
                        clicked_prompt = item["prompt"]
    else:
        for msg in messages:
            avatar = ":material/person:" if msg["role"] == "user" else ":material/auto_awesome:"
            with st.chat_message(msg["role"], avatar=avatar):
                if msg["role"] == "assistant":
                    _render_tool_and_source_badges(msg.get("tool_used"), msg.get("source_type"))
                    _render_agent_steps_and_sources(msg.get("metadata") or {})
                st.markdown(msg["content"])
                ts = _format_timestamp(msg.get("created_at"))
                if ts:
                    st.caption(ts)

    # Chat input
    typed_prompt = st.chat_input(
        "Ask an academic question, paste Python/Java code, calculate math, or query your PDFs...",
        submit_mode="disable",
        max_chars=MAX_INPUT_CHARS,
    )
    user_prompt = clicked_prompt or typed_prompt

    if user_prompt:
        cleaned_prompt = user_prompt.strip()
        if not cleaned_prompt:
            st.warning("Please enter a question or code snippet before sending.")
            return

        is_first = len(messages) == 0
        if is_first:
            suggestions_slot.empty()

        # Persist unsaved custom instructions automatically before calling agent.
        cleaned_instructions = custom_instructions.strip()
        if cleaned_instructions != active_conversation.get("system_prompt", "").strip():
            db.update_conversation_prompt(active_id, cleaned_instructions)

        db.add_message(active_id, "user", cleaned_prompt)
        if is_first and active_conversation["title"] == "New study chat":
            db.update_conversation_title(
                active_id,
                db.build_title_from_message(cleaned_prompt),
            )

        with st.chat_message("user", avatar=":material/person:"):
            st.markdown(cleaned_prompt)
            st.caption("Just now")

        updated_history = db.get_messages(active_id)

        with st.chat_message("assistant", avatar=":material/auto_awesome:"):
            if not api_ready:
                err_msg = (
                    "Cannot call Gemini because `GEMINI_API_KEY` is not set in `.env`. "
                    "Your message was saved in conversation history. Add your key and restart "
                    "to get AI responses — or open the **Tools** tab to run the Calculator and "
                    "static Code Analyzer offline."
                )
                st.error(err_msg, title="API key required", icon=":material/key:")
                return

            with st.status(":shimmer[Agent is analyzing your question...]", type="compact") as status:
                try:
                    agent_result: AgentResponse = run_agent(
                        user_query=cleaned_prompt,
                        history=updated_history,
                        mode=selected_mode,
                        custom_instructions=cleaned_instructions,
                        knowledge_base=kb,
                    )
                    for step in agent_result.steps:
                        step_state = "error" if step.status == "error" else "complete"
                        with status.status(
                            f"{step.display_name} ({step.duration_ms} ms)",
                            type="step",
                            state=step_state,
                        ):
                            st.markdown(step.summary)
                    status.update(
                        label=f"Completed via {agent_result.primary_tool} ({agent_result.elapsed_seconds:.1f}s)",
                        state="complete",
                    )
                except LLMServiceError as err:
                    status.update(label="Generation failed", state="error")
                    st.error(str(err), title="Could not generate response", icon=":material/error:")
                    return

            _render_tool_and_source_badges(agent_result.primary_tool, agent_result.source_type)
            st.markdown(agent_result.answer)

            if agent_result.retrieved_chunks:
                with st.expander(
                    f"Retrieved document excerpts ({len(agent_result.retrieved_chunks)})",
                    icon=":material/description:",
                ):
                    for idx, chunk in enumerate(agent_result.retrieved_chunks, start=1):
                        st.markdown(
                            f"**{idx}. {chunk.get('source', 'PDF')}** — "
                            f"Page {chunk.get('page', '?')} (relevance {chunk.get('score', 0):.2f})"
                        )
                        st.caption(str(chunk.get("content", ""))[:450])

            db.add_message(
                conversation_id=active_id,
                role="assistant",
                content=agent_result.answer,
                tool_used=agent_result.primary_tool,
                source_type=agent_result.source_type,
                metadata=agent_result.to_metadata(),
            )
            st.rerun()


def render_documents_view(kb: VectorKnowledgeBase) -> None:
    """Render the PDF knowledge base upload, inspection, and search page."""
    st.title("PDF Knowledge Base (RAG)", icon=":material/menu_book:")

    if not has_gemini_api_key():
        render_api_setup_notice()

    with st.container(border=True):
        st.subheader("Upload lecture notes or textbooks", icon=":material/upload_file:")
        uploaded_files = st.file_uploader(
            "Select one or more PDF files",
            type=["pdf"],
            accept_multiple_files=True,
            key="docs_page_uploader",
        )
        col_idx, col_clr = st.columns([2, 1], gap="small")
        with col_idx:
            if st.button(
                "Process & index PDFs",
                icon=":material/database:",
                type="primary",
                disabled=not uploaded_files,
                width="stretch",
                key="docs_page_index_btn",
            ):
                _process_uploaded_pdfs(uploaded_files, kb)
                st.rerun()
        with col_clr:
            if st.button(
                "Clear knowledge base",
                icon=":material/delete_sweep:",
                width="stretch",
                key="docs_page_clear_btn",
            ):
                kb.clear()
                db.clear_documents()
                st.toast("All indexed PDFs removed.", icon=":material/check:")
                st.rerun()

    indexed = db.get_documents()
    st.subheader("Indexed documents", icon=":material/inventory_2:")
    if indexed:
        total_pages = sum(int(d.get("page_count", 0)) for d in indexed)
        total_chunks = sum(int(d.get("chunk_count", 0)) for d in indexed)
        m1, m2, m3 = st.columns(3)
        m1.metric("Documents", len(indexed), border=True)
        m2.metric("Total pages", total_pages, border=True)
        m3.metric("Vector chunks", total_chunks, border=True)

        rows = [
            {
                "File": d["filename"],
                "Pages": d["page_count"],
                "Chunks": d["chunk_count"],
                "Indexed": _format_timestamp(d.get("created_at")),
            }
            for d in indexed
        ]
        st.dataframe(
            rows,
            width="stretch",
            hide_index=True,
            alt="List of uploaded PDF documents indexed in FAISS with page and chunk counts",
        )
    else:
        st.info(
            "No PDF documents are indexed yet. Upload lecture notes or a textbook chapter above "
            "to enable grounded question answering with page citations.",
            icon=":material/info:",
        )

    st.subheader("Test semantic document search", icon=":material/search:")
    with st.form("doc_search_form"):
        search_query = st.text_input(
            "Search query",
            placeholder="Example: What is the difference between process and thread?",
        )
        submitted = st.form_submit_button("Search FAISS index", icon=":material/search:", type="primary")
    if submitted:
        res = search_documents(search_query, knowledge_base=kb)
        if not res.get("success"):
            st.error(res.get("error", "Search failed."), icon=":material/error:")
        elif not res.get("found"):
            st.warning(res.get("summary", "No matching excerpts found."), icon=":material/search_off:")
        else:
            st.success(res["summary"], icon=":material/check_circle:")
            for idx, chunk in enumerate(res["chunks"], start=1):
                with st.container(border=True):
                    st.markdown(
                        f"**Excerpt {idx} — {chunk['source']} (Page {chunk['page']})** "
                        f":violet-badge[Relevance {chunk['score']:.2f}]"
                    )
                    st.write(chunk["content"])


def _clear_calc_tool() -> None:
    st.session_state["tools_calc_expr"] = ""
    st.session_state.pop("tools_calc_result", None)


def _clear_code_tool() -> None:
    st.session_state["tools_code_input"] = ""
    st.session_state["tools_code_lang"] = "Auto-detect"
    st.session_state.pop("tools_code_result", None)


def _clear_doc_tool() -> None:
    st.session_state["tools_doc_query"] = ""
    st.session_state.pop("tools_doc_result", None)


def render_tools_view(kb: VectorKnowledgeBase) -> None:
    """Render an interactive workbench for the three real agent tools."""
    st.title("Tools Workbench", icon=":material/build:")
    st.caption(
        "Test each real tool directly — safe AST math evaluation, static Python/Java "
        "code analysis (never executes untrusted code), and FAISS document search."
    )

    # Seed defaults once so Clear callbacks can reset inputs cleanly.
    st.session_state.setdefault("tools_calc_expr", "10000 * (1 + 0.08/4)^(4*5)")
    st.session_state.setdefault(
        "tools_code_input",
        (
            "def average(nums=[]):\n"
            "    total = 0\n"
            "    for i in range(len(nums)):\n"
            "        total += nums[i]\n"
            "    return total / len(nums)\n"
        ),
    )
    st.session_state.setdefault("tools_code_lang", "Auto-detect")
    st.session_state.setdefault("tools_doc_query", "")

    tab_calc, tab_code, tab_doc = st.tabs(
        [
            ":material/calculate: Calculator",
            ":material/bug_report: Code Analyzer",
            ":material/find_in_page: Document Search",
        ]
    )

    with tab_calc:
        st.caption(
            "Supports `+ - * / // % ^`, constants (`pi`, `e`, `tau`), and safe functions "
            "(`sqrt`, `sin`, `cos`, `tan`, `log`, `log10`, `log2`, `exp`, `factorial`, `gcd`, `lcm`). "
            "Uses Python's AST parser — never unrestricted `eval()`."
        )
        with st.form("calc_form"):
            expr = st.text_input(
                "Mathematical expression",
                key="tools_calc_expr",
                placeholder="e.g., sqrt(144) + log10(1000) * 2^5",
            )
            with st.container(horizontal=True):
                calc_submit = st.form_submit_button(
                    "Calculate safely",
                    icon=":material/calculate:",
                    type="primary",
                )
                st.form_submit_button(
                    "Clear",
                    icon=":material/cleaning_services:",
                    on_click=_clear_calc_tool,
                )
        if calc_submit:
            st.session_state["tools_calc_result"] = calculate_expression(expr)
        if result := st.session_state.get("tools_calc_result"):
            if result["success"]:
                st.metric(
                    label=f"Result for `{result['expression']}`",
                    value=result["formatted_result"],
                    border=True,
                )
            else:
                st.error(result["error"], title="Calculation error", icon=":material/error:")

    with tab_code:
        st.caption(
            "Analyzes Python or Java code **statically** without ever running or compiling "
            "untrusted user code."
        )
        with st.form("code_analysis_form"):
            lang = st.segmented_control(
                "Language",
                options=["Auto-detect", "Python", "Java"],
                key="tools_code_lang",
            ) or "Auto-detect"
            code_input = st.text_area(
                "Paste Python or Java code",
                height=220,
                key="tools_code_input",
                placeholder="Paste Python or Java code here...",
            )
            with st.container(horizontal=True):
                analyze_submit = st.form_submit_button(
                    "Analyze code (static)",
                    icon=":material/bug_report:",
                    type="primary",
                )
                st.form_submit_button(
                    "Clear",
                    icon=":material/cleaning_services:",
                    on_click=_clear_code_tool,
                )
        if analyze_submit:
            lang_arg = "auto" if lang == "Auto-detect" else lang.lower()
            st.session_state["tools_code_result"] = analyze_code(code_input, language=lang_arg)
        if analysis := st.session_state.get("tools_code_result"):
            if not analysis["success"]:
                st.error(analysis["error"], icon=":material/error:")
            else:
                st.success(analysis["summary"], icon=":material/check_circle:")
                stats = analysis["stats"]
                scols = st.columns(min(len(stats), 5))
                for col, (k, v) in zip(scols, stats.items()):
                    col.metric(k.replace("_", " ").capitalize(), str(v), border=True)

                issues = analysis["issues"]
                if not issues:
                    st.info("No common static issues detected!", icon=":material/verified:")
                else:
                    for issue in issues:
                        sev = issue["severity"]
                        line_txt = f"Line {issue['line']}" if issue.get("line") else "General"
                        body = f"**{line_txt}:** {issue['message']}\n\nTip: {issue['suggestion']}"
                        if sev == "error":
                            st.error(body, icon=":material/error:")
                        elif sev == "warning":
                            st.warning(body, icon=":material/warning:")
                        else:
                            st.info(body, icon=":material/info:")

    with tab_doc:
        st.caption("Run a direct FAISS vector search across your uploaded PDF notes.")
        with st.form("tools_doc_search_form"):
            q = st.text_input(
                "Document search query",
                key="tools_doc_query",
                placeholder="e.g., Explain normalization forms",
            )
            with st.container(horizontal=True):
                s_btn = st.form_submit_button(
                    "Search documents",
                    icon=":material/search:",
                    type="primary",
                )
                st.form_submit_button(
                    "Clear",
                    icon=":material/cleaning_services:",
                    on_click=_clear_doc_tool,
                )
        if s_btn:
            st.session_state["tools_doc_result"] = search_documents(q, knowledge_base=kb)
        if res := st.session_state.get("tools_doc_result"):
            if not res.get("success"):
                st.error(res.get("error", "Search failed."), icon=":material/error:")
            elif not res.get("found"):
                st.warning(res.get("summary", "No matching excerpts."), icon=":material/search_off:")
            else:
                st.success(res["summary"], icon=":material/check_circle:")
                for chunk in res["chunks"]:
                    with st.container(border=True):
                        st.markdown(
                            f"**{chunk['source']} — Page {chunk['page']}** "
                            f":violet-badge[Relevance {chunk['score']:.2f}]"
                        )
                        st.write(chunk["content"])


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
active_conversation = ensure_active_conversation()
kb = get_knowledge_base()
nav_page, custom_instructions = render_sidebar(active_conversation, kb)

if nav_page == "Chat":
    render_chat_view(active_conversation, custom_instructions, kb)
elif nav_page == "Documents":
    render_documents_view(kb)
else:
    render_tools_view(kb)