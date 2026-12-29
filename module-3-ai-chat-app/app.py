"""
app.py - Main Streamlit entry point for the beginner-friendly AI Chat App.

Features included:
1. Clean, responsive chat interface with streaming AI responses.
2. Persistent SQLite conversation history across refreshes and restarts.
3. Sidebar with "New Chat", conversation switching, and delete controls.
4. Per-conversation Custom Instructions (system prompt) saved in SQLite.
5. Safe secret loading (never hardcodes API keys) and friendly error handling.

Run this file with:
    streamlit run app.py
"""

from __future__ import annotations

import streamlit as st

import database as db
from ai_service import AIServiceError, stream_chat_response
from config import DEFAULT_SYSTEM_PROMPT, get_groq_api_key

# Must be the very first Streamlit command in the script.
st.set_page_config(
    page_title="ChattyAI",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Make sure SQLite tables exist before any queries run.
db.init_db()


def inject_custom_css(dark_mode: bool = False) -> None:
    """Apply clean spacing, responsive mobile sizing, and optional dark mode."""
    base_css = """
        /* Keep main chat area comfortable on large screens and full-width on mobile */
        .block-container {
            padding-top: 2rem;
            padding-bottom: 4.5rem;
            max-width: 920px;
        }
        /* Left-align conversation titles in sidebar buttons and truncate long names */
        section[data-testid="stSidebar"] .stButton button {
            padding-left: 0.5rem;
            padding-right: 0.5rem;
        }
        section[data-testid="stSidebar"] .stButton button p {
            text-align: left;
            overflow: hidden;
            text-overflow: ellipsis;
            white-space: nowrap;
            font-size: 1.05rem;
        }
        /* Larger, easier-to-read text across all sidebar elements */
        section[data-testid="stSidebar"] h2 {
            font-size: 1.7rem;
        }
        section[data-testid="stSidebar"] h3 {
            font-size: 1.35rem;
        }
        section[data-testid="stSidebar"] [data-testid="stExpander"] summary p {
            font-size: 1.08rem;
            font-weight: 500;
        }
        section[data-testid="stSidebar"] [data-testid="stCaptionContainer"] p {
            font-size: 0.98rem;
            line-height: 1.45;
        }
        section[data-testid="stSidebar"] .stTextArea textarea,
        section[data-testid="stSidebar"] .stTextInput input {
            font-size: 1.02rem;
            line-height: 1.5;
        }
        /* Compact single-line starter suggestion pills below the subtitle */
        [data-testid="stMain"] .stButton button {
            border-radius: 10px;
            padding: 0.55rem 0.9rem;
            justify-content: center;
            text-align: center;
            background-color: #FFFFFF;
            border: 1px solid #D1D5DB;
            transition: border-color 0.15s ease, transform 0.1s ease;
        }
        [data-testid="stMain"] .stButton button:hover {
            border-color: #2563EB;
            background-color: #EFF6FF;
        }
        [data-testid="stMain"] .stButton button p {
            text-align: center;
            line-height: 1.4;
            font-size: 0.94rem;
            white-space: nowrap;
            overflow: hidden;
            text-overflow: ellipsis;
        }
        /* Keep top-right dark mode toggle neatly aligned and larger */
        [data-testid="stMain"] [data-testid="stToggle"] {
            display: flex;
            justify-content: flex-end;
        }
        [data-testid="stMain"] [data-testid="stToggle"] label {
            transform: scale(1.12);
            transform-origin: right center;
        }
        [data-testid="stMain"] [data-testid="stToggle"] label p {
            font-size: 1.12rem;
            font-weight: 500;
        }
        /* Readable intro description below the main title */
        .app-subtitle {
            font-size: 1.1rem;
            line-height: 1.6;
            color: #475569;
            margin: -0.25rem 0 1.25rem 0;
        }
        /* Mobile-friendly spacing and touch target sizes */
        @media (max-width: 768px) {
            .block-container {
                padding-top: 1.25rem;
                padding-left: 1rem;
                padding-right: 1rem;
                padding-bottom: 5rem;
            }
            section[data-testid="stSidebar"] .stButton button,
            [data-testid="stChatInputSubmitButton"] {
                min-height: 44px;
            }
            [data-testid="stMain"] .stButton button p {
                white-space: normal;
            }
        }
    """

    dark_css = """
        .stApp,
        [data-testid="stAppViewContainer"],
        [data-testid="stMain"],
        [data-testid="stMainBlockContainer"],
        section.main,
        [data-testid="stHeader"],
        div[data-testid="stBottom"],
        div[data-testid="stBottom"] > div,
        div[data-testid="stBottom"] > div > div,
        [data-testid="stBottomBlockContainer"] {
            background-color: #0F172A !important;
            color: #F1F5F9 !important;
        }
        section[data-testid="stSidebar"],
        section[data-testid="stSidebar"] > div {
            background-color: #1E293B !important;
            color: #F1F5F9 !important;
            border-right: 1px solid #334155;
        }
        h1, h2, h3, h4, h5, h6, p, span, label, li, div[data-testid="stMarkdownContainer"] {
            color: #F1F5F9;
        }
        small, .stCaption, [data-testid="stCaptionContainer"] p, .app-subtitle {
            color: #CBD5E1 !important;
        }
        hr {
            border-color: #334155 !important;
        }
        [data-testid="stChatMessage"] {
            background-color: #1E293B !important;
            border: 1px solid #334155;
            border-radius: 12px;
            padding: 0.75rem 1rem;
        }
        [data-testid="stExpander"] details {
            background-color: #0F172A !important;
            border: 1px solid #334155 !important;
            border-radius: 10px;
            overflow: hidden;
        }
        [data-testid="stExpander"] summary,
        [data-testid="stExpander"] details[open] > summary,
        [data-testid="stExpander"] summary:focus {
            background-color: #0F172A !important;
            color: #F1F5F9 !important;
        }
        [data-testid="stExpander"] summary:hover,
        [data-testid="stExpander"] details[open] > summary:hover {
            background-color: #1E293B !important;
            color: #F1F5F9 !important;
        }
        [data-testid="stExpander"] summary p,
        [data-testid="stExpander"] summary span,
        [data-testid="stExpander"] summary div {
            background-color: transparent !important;
            color: #F1F5F9 !important;
        }
        [data-testid="stExpander"] summary svg {
            fill: #F1F5F9 !important;
            color: #F1F5F9 !important;
        }
        [data-testid="stExpanderDetails"] {
            background-color: #0F172A !important;
        }
        .stTextInput input,
        .stTextArea textarea {
            background-color: #0F172A !important;
            color: #F1F5F9 !important;
            border: 1px solid #475569 !important;
        }
        /* Seamless dark chat input pill (fixes white inner frame and side bars) */
        [data-testid="stChatInput"],
        [data-testid="stChatInput"] > div,
        [data-testid="stChatInput"] > div > div,
        [data-testid="stChatInput"] [data-baseweb="textarea"],
        [data-testid="stChatInput"] [data-baseweb="base-input"] {
            background-color: #1E293B !important;
            border-color: #475569 !important;
            color: #F1F5F9 !important;
        }
        [data-testid="stChatInput"] {
            border: 1px solid #475569 !important;
            border-radius: 20px !important;
            overflow: hidden;
        }
        [data-testid="stChatInput"] textarea {
            background-color: transparent !important;
            color: #F1F5F9 !important;
            border: none !important;
            box-shadow: none !important;
            caret-color: #F1F5F9 !important;
        }
        [data-testid="stChatInputSubmitButton"] {
            background-color: #334155 !important;
            color: #F1F5F9 !important;
            border-radius: 10px !important;
        }
        [data-testid="stChatInputSubmitButton"]:hover:not(:disabled) {
            background-color: #2563EB !important;
            color: #FFFFFF !important;
        }
        [data-testid="stChatInputSubmitButton"] svg {
            fill: #F1F5F9 !important;
            color: #F1F5F9 !important;
        }
        [data-testid="stChatInput"] textarea::placeholder,
        .stTextInput input::placeholder,
        .stTextArea textarea::placeholder {
            color: #94A3B8 !important;
        }
        .stButton button[kind="secondary"],
        .stButton button[data-testid="stBaseButton-secondary"] {
            background-color: #0F172A !important;
            color: #F1F5F9 !important;
            border: 1px solid #334155 !important;
        }
        .stButton button[kind="secondary"]:hover,
        .stButton button[data-testid="stBaseButton-secondary"]:hover {
            background-color: #334155 !important;
            border-color: #475569 !important;
        }
        .stButton button[kind="primary"],
        .stButton button[data-testid="stBaseButton-primary"] {
            background-color: #2563EB !important;
            color: #FFFFFF !important;
            border: 1px solid #2563EB !important;
        }
        [data-testid="stMain"] .stButton button {
            background-color: #1E293B !important;
            border: 1px solid #334155 !important;
            color: #F1F5F9 !important;
        }
        [data-testid="stMain"] .stButton button:hover {
            border-color: #3B82F6 !important;
            background-color: #273449 !important;
        }
        code {
            background-color: #334155 !important;
            color: #E2E8F0 !important;
        }
    """

    theme_css = dark_css if dark_mode else ""
    st.markdown(f"<style>{base_css}{theme_css}</style>", unsafe_allow_html=True)


def ensure_active_conversation() -> dict:
    """
    Guarantee there is always a valid active conversation selected.

    On first launch (or after deleting the last chat), a fresh conversation
    is created automatically so the user can start typing right away.
    """
    conversations = db.get_conversations()
    active_id = st.session_state.get("active_conversation_id")

    valid_ids = {conv["id"] for conv in conversations}
    if active_id not in valid_ids:
        if conversations:
            active_id = conversations[0]["id"]
        else:
            active_id = db.create_conversation(
                title="New Chat",
                system_prompt=DEFAULT_SYSTEM_PROMPT,
            )
        st.session_state.active_conversation_id = active_id

    active_conv = db.get_conversation(active_id)
    if active_conv is None:
        active_id = db.create_conversation(
            title="New Chat",
            system_prompt=DEFAULT_SYSTEM_PROMPT,
        )
        st.session_state.active_conversation_id = active_id
        active_conv = db.get_conversation(active_id)
    return active_conv  # type: ignore[return-value]


def start_new_chat() -> None:
    """Create a fresh conversation in SQLite and select it."""
    new_id = db.create_conversation(
        title="New Chat",
        system_prompt=DEFAULT_SYSTEM_PROMPT,
    )
    st.session_state.active_conversation_id = new_id
    st.session_state.pop("renaming_conversation_id", None)

def _reset_instructions(conv_id: int, key: str):
    db.update_conversation_prompt(conv_id, DEFAULT_SYSTEM_PROMPT)
    st.session_state[key] = DEFAULT_SYSTEM_PROMPT

def render_sidebar(active_conversation: dict) -> str:
    """
    Render the sidebar and return the current custom instructions text.

    Using a conversation-specific widget key (`custom_instructions_{id}`)
    ensures switching chats always displays that chat's saved instructions.
    """
    active_id = active_conversation["id"]

    with st.sidebar:
        st.markdown("## 💬 ChattyAI")
        if st.button("New Chat", use_container_width=True, type="primary"):
            start_new_chat()
            st.rerun()

        st.divider()

        # ---- Custom Instructions ----
        with st.expander("⚙️ Custom Instructions", expanded=False):
            st.caption(
                "Tell the AI how to behave in this chat "
                "(tone, role, format, or skill level)."
            )
            instructions_key = f"custom_instructions_{active_id}"
            instructions_text = st.text_area(
                "System prompt",
                value=active_conversation["system_prompt"],
                height=145,
                key=instructions_key,
                label_visibility="collapsed",
                placeholder="Example: Explain everything like I'm a beginner using short bullet points.",
            )
            col_save, col_reset = st.columns(2)
            with col_save:
                if st.button("Save", key=f"save_prompt_{active_id}", use_container_width=True):
                    db.update_conversation_prompt(active_id, instructions_text)
                    st.toast("Custom instructions saved!", icon="✅")
            with col_reset:
                if st.button(
                    "Reset",
                    key=f"reset_prompt_{active_id}",
                    use_container_width=True,
                    on_click=_reset_instructions,
                    args=(active_id, instructions_key),
                ):
                    st.toast("Reset to default instructions.", icon="↩️")


        st.divider()

        # ---- Conversation History ----
        st.subheader("Chat History")
        conversations = db.get_conversations()
        renaming_id = st.session_state.get("renaming_conversation_id")

        for conv in conversations:
            is_active = conv["id"] == active_id
            col_title, col_rename, col_delete = st.columns(
                [3.6, 1.1, 1.1],
                gap="small",
                vertical_alignment="center",
            )
            with col_title:
                button_label = f"● {conv['title']}" if is_active else conv["title"]
                if st.button(
                    button_label,
                    key=f"select_chat_{conv['id']}",
                    use_container_width=True,
                    type="primary" if is_active else "secondary",
                    help=conv["title"],
                ):
                    st.session_state.active_conversation_id = conv["id"]
                    st.rerun()
            with col_rename:
                if st.button(
                    "✏️",
                    key=f"rename_chat_{conv['id']}",
                    help="Rename this conversation",
                    use_container_width=True,
                ):
                    st.session_state.renaming_conversation_id = conv["id"]
                    st.rerun()
            with col_delete:
                if st.button(
                    "🗑️",
                    key=f"delete_chat_{conv['id']}",
                    help="Delete this conversation",
                    use_container_width=True,
                ):
                    db.delete_conversation(conv["id"])
                    if is_active:
                        st.session_state.pop("active_conversation_id", None)
                    if renaming_id == conv["id"]:
                        st.session_state.pop("renaming_conversation_id", None)
                        st.session_state.pop(f"rename_input_{conv['id']}", None)
                    st.rerun()

            if renaming_id == conv["id"]:
                rename_input_key = f"rename_input_{conv['id']}"
                new_title = st.text_input(
                    "New chat name",
                    value=conv["title"],
                    key=rename_input_key,
                    label_visibility="collapsed",
                    placeholder="Enter new chat name...",
                )
                col_save_name, col_cancel_name = st.columns(2, gap="small")
                with col_save_name:
                    if st.button(
                        "Save",
                        key=f"save_rename_{conv['id']}",
                        type="primary",
                        use_container_width=True,
                    ):
                        cleaned_title = new_title.strip()
                        if cleaned_title:
                            db.update_conversation_title(conv["id"], cleaned_title)
                            st.session_state.pop("renaming_conversation_id", None)
                            st.session_state.pop(rename_input_key, None)
                            st.toast("Chat renamed!", icon="✅")
                            st.rerun()
                        else:
                            st.warning("Please enter a chat name.")
                with col_cancel_name:
                    if st.button(
                        "Cancel",
                        key=f"cancel_rename_{conv['id']}",
                        use_container_width=True,
                    ):
                        st.session_state.pop("renaming_conversation_id", None)
                        st.session_state.pop(rename_input_key, None)
                        st.rerun()

    return instructions_text


STARTER_CARDS = [
    {
        "title": "✉️ Write a letter",
        "description": "Draft a polite email or formal letter",
        "prompt": "Help me write a polite, professional letter. Ask me who it is for and what it should say.",
    },
    {
        "title": "🔍 Search & Explain",
        "description": "Break down any topic in simple terms",
        "prompt": "Explain an interesting science or tech topic in simple terms for a beginner.",
    },
    {
        "title": "💡 Brainstorm ideas",
        "description": "Get fresh ideas for projects or writing",
        "prompt": "Give me 5 creative beginner-friendly project ideas I can build this week.",
    },
    {
        "title": "📝 Summarize text",
        "description": "Turn long notes into short bullet points",
        "prompt": "I want to summarize some text into bullet points. Invite me to paste it.",
    },
]


def render_starter_cards() -> str | None:
    """Display clickable starter cards in a 2-column grid and return the chosen prompt."""
    selected_prompt: str | None = None
    for row_start in range(0, len(STARTER_CARDS), 2):
        cols = st.columns(2, gap="small")
        for col, card in zip(cols, STARTER_CARDS[row_start : row_start + 2]):
            with col:
                label = f"**{card['title']}** {card['description']}"
                if st.button(
                    label,
                    key=f"starter_card_{row_start}_{card['title']}",
                    use_container_width=True,
                ):
                    selected_prompt = card["prompt"]
    return selected_prompt


def main() -> None:
    dark_mode = db.get_app_setting("theme", "light") == "dark"
    inject_custom_css(dark_mode)

    has_api_key = bool(get_groq_api_key())
    active_conversation = ensure_active_conversation()
    active_id = active_conversation["id"]

    current_instructions = render_sidebar(active_conversation)

    # ---- Main Header (Title + Top-Right Dark Mode Toggle) ----
    col_title, col_theme = st.columns([4.8, 1.4], vertical_alignment="center")
    with col_title:
        st.title("💬🤖 ChattyAI")
    with col_theme:
        new_dark_mode = st.toggle(
            "🌙 Dark",
            value=dark_mode,
            key="dark_mode_toggle",
        )
        if new_dark_mode != dark_mode:
            db.set_app_setting("theme", "dark" if new_dark_mode else "light")
            st.rerun()

    st.markdown(
        '<p class="app-subtitle">'
        "ChattyAI can answer questions, explain concepts, and help with writing, coding, "
        "translations, math, and planning—just let it know what you need and it will provide "
        "clear, concise help in a friendly tone."
        "</p>",
        unsafe_allow_html=True,
    )

    if not has_api_key:
        st.warning(
            "No `GROQ_API_KEY` found yet. Add `GROQ_API_KEY` to your `.env` or `api_key.env` "
            "file (or `.streamlit/secrets.toml`) and restart Streamlit to start chatting. "
            "(You can still explore New Chat, Chat History, and Custom Instructions right now.)",
            icon="⚠️",
        )

    # Load messages directly from SQLite (single source of truth).
    messages = db.get_messages(active_id)
    clicked_prompt: str | None = None
    cards_slot = st.empty()

    if not messages:
        with cards_slot.container():
            clicked_prompt = render_starter_cards()
    else:
        for message in messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

    # ---- Chat Input & AI Response ----
    typed_prompt = st.chat_input("Type your message here...")
    user_prompt = clicked_prompt or typed_prompt

    if user_prompt:
        is_first_message = len(messages) == 0
        if is_first_message:
            cards_slot.empty()

        # If the user typed new custom instructions and forgot to click Save,
        # persist them automatically before sending the message.
        cleaned_instructions = current_instructions.strip()
        if cleaned_instructions != active_conversation["system_prompt"].strip():
            db.update_conversation_prompt(active_id, cleaned_instructions)

        # Save the user message immediately so it stays recorded even if the API fails.
        db.add_message(active_id, "user", user_prompt)
        if is_first_message and active_conversation["title"] == "New Chat":
            db.update_conversation_title(
                active_id,
                db.build_title_from_message(user_prompt),
            )

        with st.chat_message("user"):
            st.markdown(user_prompt)

        updated_history = db.get_messages(active_id)

        with st.chat_message("assistant"):
            try:
                response_stream = stream_chat_response(
                    history=updated_history,
                    system_prompt=cleaned_instructions,
                )
                assistant_reply = st.write_stream(response_stream)
                if assistant_reply:
                    db.add_message(active_id, "assistant", str(assistant_reply))
                if is_first_message:
                    st.rerun()
            except AIServiceError as err:
                st.error(str(err))


if __name__ == "__main__":
    main()
