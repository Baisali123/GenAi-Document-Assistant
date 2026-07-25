import json
import re
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv
from streamlit_mic_recorder import speech_to_text

from src.knowledge_assistant.agents import AgenticRAGOrchestrator
from src.knowledge_assistant.ingestion import chunk_text, extract_text_from_uploaded_file
from src.knowledge_assistant.rag import DocumentKnowledgeBase

load_dotenv()

st.set_page_config(page_title="Enterprise AI Knowledge Assistant", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(180deg, #0b1220 0%, #111827 100%);
    }

    header[data-testid="stHeader"] {
        display: none;
    }

    .block-container {
        padding-top: 1.1rem;
    }

    div[data-testid="stAppViewContainer"] > .main {
        position: relative;
        z-index: 2;
    }

    .stApp, .stMarkdown, .stText, .stCaption, .stButton, .stTextInput, .stTextArea, .stFileUploader {
        font-size: 0.93rem;
    }

    h1 {
        font-size: 1.85rem !important;
        color: #F8FAFC !important;
    }

    h2 {
        font-size: 1.3rem !important;
        color: #F8FAFC !important;
    }

    h3 {
        font-size: 1.08rem !important;
        color: #E5E7EB !important;
    }

    p, .stCaption, .stText {
        color: #CBD5E1 !important;
    }

    [data-testid="stSidebar"] {
        background-color: #0f172a !important;
        border-right: 1px solid #1f2937;
    }

    div[data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #111827 !important;
        border: 1px solid #273244 !important;
        border-radius: 16px !important;
        box-shadow: 0 14px 28px rgba(0, 0, 0, 0.28) !important;
    }

    .stTextInput input, .stTextArea textarea {
        border: 1px solid #334155 !important;
        background-color: #0b1220 !important;
        color: #E5E7EB !important;
        border-radius: 10px !important;
    }

    .stTextInput input:focus, .stTextArea textarea:focus {
        border-color: #7C83FF !important;
        box-shadow: 0 0 0 2px rgba(124, 131, 255, 0.24) !important;
    }

    div[data-testid="stFileUploader"] {
        background: #111827 !important;
        border: 1px solid #334155 !important;
        border-radius: 12px !important;
    }

    div[data-testid="stButton"] > button {
        color: #FFFFFF !important;
        border: 0 !important;
        border-radius: 10px !important;
        box-shadow: 0 6px 14px rgba(0, 0, 0, 0.28);
        font-weight: 600 !important;
    }

    /* Keep generic secondary buttons visible but subdued */
    div[data-testid="stButton"] > button:not([kind="primary"]) {
        background: linear-gradient(90deg, #334155 0%, #1f2937 100%) !important;
    }

    div[data-testid="stButton"] > button:not([kind="primary"]):hover {
        filter: brightness(0.95);
    }

    div[data-testid="stButton"] > button[kind="primary"] {
        background: linear-gradient(90deg, #7C83FF 0%, #5B67F1 100%) !important;
        color: #FFFFFF !important;
        border-color: transparent !important;
    }

    div[data-testid="stButton"] > button[kind="primary"]:hover {
        background: linear-gradient(90deg, #6E76F5 0%, #4F5AE0 100%) !important;
        border-color: #6E76F5 !important;
    }

    /* Upload widget action button(s) - red */
    [class*="st-key-uploader_widget"] section button {
        background: linear-gradient(90deg, #ef4444 0%, #dc2626 100%) !important;
        color: #FFFFFF !important;
        border-color: transparent !important;
        border-radius: 10px !important;
        box-shadow: 0 6px 14px rgba(0, 0, 0, 0.28) !important;
        font-weight: 600 !important;
    }

    /* Ingest documents button - ultramarine */
    [class*="st-key-ingest_btn"] > div[data-testid="stButton"] > button {
        background: linear-gradient(90deg, #4c5bff 0%, #3952ff 100%) !important;
        color: #FFFFFF !important;
        border-color: transparent !important;
    }

    [class*="st-key-ingest_btn"] > div[data-testid="stButton"] > button:hover {
        background: linear-gradient(90deg, #4250ea 0%, #2f44e9 100%) !important;
    }

    /* Get Answer button - green */
    [class*="st-key-get_answer_btn"] > div[data-testid="stButton"] > button {
        background: linear-gradient(90deg, #22c55e 0%, #16a34a 100%) !important;
        color: #FFFFFF !important;
        border-color: transparent !important;
    }

    [class*="st-key-get_answer_btn"] > div[data-testid="stButton"] > button:hover {
        background: linear-gradient(90deg, #1fb255 0%, #15803d 100%) !important;
    }

    /* Voice recorder area / button - pink (best effort; component may be in iframe) */
    [class*="st-key-voice_search"] button {
        background: linear-gradient(90deg, #ec4899 0%, #db2777 100%) !important;
        color: #FFFFFF !important;
        border-color: transparent !important;
        border-radius: 10px !important;
        box-shadow: 0 6px 14px rgba(0, 0, 0, 0.28) !important;
        font-weight: 600 !important;
    }

    [class*="st-key-voice_search"] iframe {
        border: 1px solid #ec4899 !important;
        border-radius: 10px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

PROJECT_ROOT = Path(__file__).resolve().parent
HISTORY_DIR = PROJECT_ROOT / "history"


def normalize_email(email: str) -> str:
    return email.strip().lower()


def is_valid_email(email: str) -> bool:
    return bool(re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email))


def history_file_for_email(email: str) -> Path:
    safe_email = normalize_email(email).replace("@", "_at_").replace(".", "_")
    return HISTORY_DIR / f"{safe_email}.json"


def load_history(email: str):
    history_file = history_file_for_email(email)
    if history_file.exists():
        try:
            return json.loads(history_file.read_text(encoding="utf-8"))
        except Exception:
            return []
    return []


def save_history(email: str, history):
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    history_file = history_file_for_email(email)
    history_file.write_text(json.dumps(history, indent=2), encoding="utf-8")


# Session state init
if "kb" not in st.session_state:
    st.session_state.kb = DocumentKnowledgeBase(persist_directory=str(PROJECT_ROOT / ".chroma"))
    st.session_state.orchestrator = AgenticRAGOrchestrator(st.session_state.kb)

if "user_email" not in st.session_state:
    st.session_state.user_email = ""

if "history" not in st.session_state:
    st.session_state.history = []

if "guest_question_used" not in st.session_state:
    st.session_state.guest_question_used = False

if "question_input" not in st.session_state:
    st.session_state.question_input = ""


st.title("Enterprise AI Knowledge Assistant")
st.caption("Upload documents, ask with voice or text, and explore reliable answers.")


# Sidebar
with st.sidebar:
    st.header("Options")
    st.write("This app supports PDF, TXT, CSV, and Excel files.")

    input_email = st.text_input(
        "Email ID",
        value=st.session_state.user_email,
        placeholder="name@company.com",
        help="Enter your email to keep separate search history.",
    )

    if input_email.strip():
        normalized_email = normalize_email(input_email)
        if is_valid_email(normalized_email):
            if normalized_email != st.session_state.user_email:
                st.session_state.user_email = normalized_email
                st.session_state.history = load_history(normalized_email)
                st.success(f"Signed in as {normalized_email}")
        else:
            st.error("Please enter a valid email address.")
    else:
        # One-time clear for current session if user deletes email text
        st.session_state.user_email = ""
        st.session_state.history = []

    if not st.session_state.user_email:
        st.caption("Guest mode allows 1 question without history.")
        st.caption("Guest Mode")
    else:
        st.caption("Signed in. History is saved for this email.")
        st.caption("Authenticated")

    if st.button("Clear history", key="clear_history_btn"):
        if not st.session_state.user_email:
            st.warning("Enter your email first.")
        else:
            st.session_state.history = []
            save_history(st.session_state.user_email, st.session_state.history)
            st.success("Chat history cleared for this email.")


upload_card = st.container(border=True)
with upload_card:
    st.caption("Step 1")
    st.subheader("Upload Documents")
    st.caption("Drop one or more documents to build your private knowledge base.")
    uploaded_files = st.file_uploader(
        "Choose one or more files",
        type=["pdf", "txt", "csv", "xlsx", "xls"],
        accept_multiple_files=True,
        key="uploader_widget",
    )

    if st.button("Ingest documents", key="ingest_btn"):
        if not uploaded_files:
            st.warning("Please select one or more files before ingesting.")
        else:
            with st.spinner("Processing documents..."):
                try:
                    all_chunks = []
                    all_metadata = []

                    for uploaded_file in uploaded_files:
                        text = extract_text_from_uploaded_file(uploaded_file)
                        chunks = chunk_text(text)

                        for chunk in chunks:
                            all_chunks.append(chunk)
                            all_metadata.append({"source": uploaded_file.name})

                    if all_chunks:
                        st.session_state.kb.add_documents(all_chunks, all_metadata)
                        st.session_state.orchestrator = AgenticRAGOrchestrator(st.session_state.kb)
                        st.success("Documents ingested successfully.")
                    else:
                        st.warning("No readable text was found in the uploaded files.")
                except Exception as e:
                    st.error(f"Error while ingesting documents: {e}")


ask_card = st.container(border=True)
with ask_card:
    st.caption("Step 2")
    st.subheader("Ask a Question")
    question_col, mic_col = st.columns([7, 3], vertical_alignment="bottom")

    # IMPORTANT: Capture voice before rendering text_area to avoid Streamlit key mutation error
    with mic_col:
        st.markdown("**Use voice to search**")
        st.caption("Tap the button, speak clearly, then submit.")
        voice_text = speech_to_text(
            language="en",
            use_container_width=True,
            just_once=True,
            key="voice_search",
        )

    if voice_text:
        st.session_state["question_input"] = voice_text
        st.success("Voice captured. You can edit the text before answering.")

    with question_col:
        st.markdown("**Type your question here**")
        question = st.text_area(
            "Type your question here",
            key="question_input",
            label_visibility="collapsed",
            placeholder="Ask your question based on uploaded documents.",
            height=90,
        )

    answer_clicked = st.button("Get Answer", type="primary", key="get_answer_btn")

if answer_clicked:
    question = (question or "").strip()
    if not question:
        st.warning("Please type a question or use voice search.")
    else:
        store_has_docs = st.session_state.kb.collection.count() > 0

        if not store_has_docs:
          st.warning("Please upload documents first, then click 'Ingest documents' before asking questions.")
        else:
            if not st.session_state.user_email and st.session_state.guest_question_used:
                st.warning(
                    "You already used 1 guest question. "
                    "Please enter your email in the sidebar to continue and save history."
                )
            else:
                with st.spinner("Generating answer..."):
                    try:
                        context = st.session_state.kb.search(question, top_k=4)
                        if not context:
                            answer = "No relevant information was found in the uploaded documents."
                        else:
                            answer = st.session_state.orchestrator.answer(question)

                        if not answer or len(str(answer).strip()) < 10:
                            answer = "The answer is too short to be reliable. Please refine your question."

                        if st.session_state.user_email:
                            st.session_state.history.append({"question": question, "answer": answer})
                            save_history(st.session_state.user_email, st.session_state.history)
                        else:
                            st.session_state.guest_question_used = True
                            st.info("Guest mode: this answer is not saved. Sign in with email to keep history.")

                        result_card = st.container(border=True)
                        with result_card:
                            st.caption("Result")
                            st.subheader("Answer")
                            st.write(answer)

                            with st.expander("Retrieved context"):
                                for idx, result in enumerate(context, start=1):
                                    st.write(f"{idx}. Source: {result['source']}")
                                    st.write(result["text"])
                                    st.write("---")

                    except Exception as e:
                        st.error(f"Error while generating the answer: {e}")


history_card = st.container(border=True)
with history_card:
    st.caption("Step 3")
    st.subheader("Previous Chat")
    if not st.session_state.user_email:
        st.info("Sign in with email to view and store previous chat history.")
    elif st.session_state.history:
        for item in reversed(st.session_state.history):
            with st.expander(f"Q: {item['question']}"):
                st.write(item["answer"])
    else:
        st.info("No previous chat history yet.")