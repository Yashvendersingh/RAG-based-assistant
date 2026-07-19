"""
ui.py

Streamlit UI for the RAG Technical Documentation Assistant.

Calls the FastAPI backend at localhost:8000.
Make sure the FastAPI server is running before launching this:
    Terminal 1: python -m uvicorn app.main:app --port 8000
    Terminal 2: python -m streamlit run ui.py

Features:
  - Ask questions about FastAPI documentation
  - See cited sources for every answer
  - View query type and retry count (shows self-corrective RAG working)
  - Submit thumbs up/down feedback on answers
  - Browse all ingested documents in the sidebar
  - Trigger re-ingestion from the sidebar
"""

import requests
import streamlit as st

API_BASE = "http://localhost:8000"


# ── Feedback helper ───────────────────────────────────────────────────────────

def send_feedback(question: str, answer: str, rating: str, comment: str):
    """POST feedback to the API and update session state on success."""
    try:
        r = requests.post(
            f"{API_BASE}/feedback",
            json={
                "question": question,
                "answer": answer,
                "rating": rating,
                "comment": comment or None,
            },
            timeout=5,
        )
        if r.status_code == 200:
            st.session_state.feedback_sent = True
            st.rerun()
        else:
            st.error("Feedback submission failed.")
    except requests.exceptions.ConnectionError:
        st.error("Could not reach API to submit feedback.")


# ── Page config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="RAG Docs Assistant",
    page_icon="📚",
    layout="wide",
)

# ── Session state defaults ────────────────────────────────────────────────────

if "last_result" not in st.session_state:
    st.session_state.last_result = None
if "last_question" not in st.session_state:
    st.session_state.last_question = ""
if "feedback_sent" not in st.session_state:
    st.session_state.feedback_sent = False


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.title("📚 RAG Assistant")
    st.caption("FastAPI Documentation Q&A")
    st.divider()

    # Ingestion controls
    st.subheader("📥 Ingestion")
    corpus_dir = st.text_input("Corpus directory", value="corpus")
    if st.button("Ingest Documents", use_container_width=True):
        with st.spinner("Ingesting..."):
            try:
                r = requests.post(
                    f"{API_BASE}/ingest",
                    json={"corpus_dir": corpus_dir},
                    timeout=120,
                )
                if r.status_code == 200:
                    data = r.json()
                    st.success(
                        f"Ingested {data['documents_ingested']} docs, "
                        f"{data['chunks_stored']} chunks"
                    )
                else:
                    st.error(f"Error: {r.json().get('detail', r.text)}")
            except requests.exceptions.ConnectionError:
                st.error("Cannot connect to API. Is the server running?")

    st.divider()

    # Document browser
    st.subheader("🗂️ Indexed Documents")
    try:
        r = requests.get(f"{API_BASE}/documents", timeout=5)
        if r.status_code == 200:
            docs = r.json().get("documents", [])
            if docs:
                for doc in docs:
                    st.markdown(f"- **{doc['source']}** — {doc['chunk_count']} chunks")
            else:
                st.caption("No documents ingested yet.")
        else:
            st.caption("Could not load documents.")
    except requests.exceptions.ConnectionError:
        st.caption("API not reachable.")

    st.divider()
    st.caption("Model: llama-3.1-8b-instant via Groq")
    st.caption("Embeddings: all-MiniLM-L6-v2 (local)")
    st.caption("Vector DB: ChromaDB (persistent)")


# ── Main area ─────────────────────────────────────────────────────────────────

st.title("Ask the FastAPI Docs")
st.caption(
    "Powered by a self-corrective RAG pipeline: "
    "Query Analysis → Retrieval → Grading → Generation"
)

# Question input
question = st.text_input(
    "Your question",
    placeholder="e.g. How do I declare path parameters in FastAPI?",
    label_visibility="collapsed",
)

col1, _ = st.columns([1, 5])
with col1:
    ask_clicked = st.button("Ask", type="primary", use_container_width=True)


# ── Query execution ───────────────────────────────────────────────────────────

if ask_clicked and question.strip():
    # Reset feedback state for new question
    st.session_state.feedback_sent = False
    with st.spinner("Thinking..."):
        try:
            r = requests.post(
                f"{API_BASE}/query",
                json={"question": question},
                timeout=60,
            )
            if r.status_code == 200:
                st.session_state.last_result = r.json()
                st.session_state.last_question = question
            else:
                st.error(f"API error: {r.json().get('detail', r.text)}")
                st.session_state.last_result = None
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to API. Make sure it's running on port 8000.")
            st.session_state.last_result = None

elif ask_clicked and not question.strip():
    st.warning("Please enter a question.")


# ── Display result ────────────────────────────────────────────────────────────

result = st.session_state.last_result

if result:
    st.divider()

    # Answer
    st.subheader("Answer")
    st.markdown(result["answer"])

    # Metadata metrics row
    col_a, col_b, col_c, col_d = st.columns(4)
    with col_a:
        st.metric("Query Type", result.get("query_type", "—"))
    with col_b:
        retry = result.get("retry_count", 0)
        st.metric(
            "Retries Used",
            retry,
            delta="limit: 2",
            delta_color="normal" if retry == 0 else "inverse",
        )
    with col_c:
        st.metric("Sources Found", len(result.get("sources", [])))
    with col_d:
        h_flag = result.get("hallucination_flag", False)
        st.metric(
            "Hallucination Check",
            "FAILED" if h_flag else "PASSED",
            delta="grounded" if not h_flag else "not grounded",
            delta_color="normal" if not h_flag else "inverse",
        )

    # Web search badge
    if result.get("web_search_used"):
        st.info("🌐 Vector store had no relevant results — answer generated from **web search** (Tavily)")

    # Sources list
    if result.get("sources"):
        st.subheader("Sources")
        for src in result["sources"]:
            st.markdown(f"- 📄 `{src}`")
    else:
        st.info("No sources — fallback answer returned.")

    # Explain self-corrective behaviour when retries happened
    if result.get("retry_count", 0) > 0:
        with st.expander("ℹ️ Self-corrective RAG triggered"):
            st.markdown(
                f"The initial retrieval returned no relevant chunks. "
                f"The query was automatically rewritten and retrieval was retried "
                f"**{result['retry_count']} time(s)** before this response was produced."
            )

    # Feedback section
    st.divider()
    st.subheader("Was this answer helpful?")

    if not st.session_state.feedback_sent:
        comment = st.text_input(
            "Optional comment",
            placeholder="What was good or bad about this answer?",
            key="fb_comment",
        )
        fb_col1, fb_col2 = st.columns(2)
        with fb_col1:
            if st.button("👍  Yes", use_container_width=True):
                send_feedback(
                    st.session_state.last_question,
                    result["answer"],
                    "up",
                    comment,
                )
        with fb_col2:
            if st.button("👎  No", use_container_width=True):
                send_feedback(
                    st.session_state.last_question,
                    result["answer"],
                    "down",
                    comment,
                )
    else:
        st.success("Feedback recorded. Thank you!")
