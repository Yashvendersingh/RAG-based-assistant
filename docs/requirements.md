# Requirements

## 1. Functional Requirements

### 1.1 Ingestion Pipeline (`POST /ingest`)

**Done looks like:**
- Accepts a list of file paths or a corpus directory path
- Loads `.md` / `.txt` files from `corpus/`
- Splits each document into chunks using the defined chunking strategy
- Embeds each chunk using `all-MiniLM-L6-v2` via `sentence-transformers`
- Stores chunks + embeddings + metadata (`source`, `chunk_index`, `doc_title`) in ChromaDB
- Returns a summary: `{ "documents_ingested": N, "chunks_stored": M }`
- Re-ingesting the same file overwrites existing chunks for that source (idempotent)

---

### 1.2 LangGraph Node: Query Analysis

**Done looks like:**
- Receives the raw user question from state
- Rewrites/expands the question into a clearer retrieval query (e.g. resolves pronouns, expands abbreviations)
- Classifies the query into one of: `conceptual | how-to | troubleshooting | api-reference`
- Writes `rewritten_query` and `query_type` to state
- Uses Groq LLM (Llama 3 or Mixtral) with a structured prompt; output parsed as plain text or simple JSON

---

### 1.3 LangGraph Node: Retrieval

**Done looks like:**
- Reads `rewritten_query` from state
- Performs vector similarity search against ChromaDB, returns top-k chunks (k=4 default)
- Each result includes: `content`, `source`, `chunk_index`, `similarity_score`
- Writes `retrieved_docs` (list of chunk dicts) to state
- If ChromaDB returns 0 results, writes empty list (downstream grading handles this)

---

### 1.4 LangGraph Node: Document Grading

**Done looks like:**
- Reads `retrieved_docs` and `rewritten_query` from state
- For each chunk, calls Groq LLM to grade it as `relevant` or `irrelevant` given the query
- Writes `graded_docs` (only relevant chunks) to state
- Writes `all_irrelevant: bool` to state — `True` if `graded_docs` is empty
- This is the decision point for the conditional edge

---

### 1.5 Conditional Edge: Grading Outcome Router

**Done looks like:**
- If `all_irrelevant == False` → route to **Generation**
- If `all_irrelevant == True` AND `retry_count < 2` → increment `retry_count`, route back to **Query Analysis** (rewrite + re-retrieve loop)
- If `all_irrelevant == True` AND `retry_count >= 2` → route to **Fallback** (return "I don't know" response)
- The retry counter logic is explicit and testable in isolation

---

### 1.6 LangGraph Node: Generation

**Done looks like:**
- Reads `graded_docs` and `rewritten_query` from state
- Calls Groq LLM with a prompt that includes only the relevant chunks as context
- Response includes inline citations referencing `source` metadata (e.g. `[source: routing.md]`)
- Writes `final_answer` and `sources_used` (list of source filenames) to state
- Does **not** hallucinate beyond the provided context — prompt explicitly instructs this

---

### 1.7 LangGraph Node: Fallback

**Done looks like:**
- Triggered when retry limit is exhausted
- Writes a fixed `final_answer`: `"I don't have enough information in the provided documentation to answer this question."`
- Writes `sources_used: []` to state
- Does not call the LLM (no wasted tokens)

---

### 1.8 API: `POST /query`

**Done looks like:**
- Accepts `{ "question": str, "session_id": str (optional) }`
- Invokes the LangGraph graph with the question
- Returns `{ "answer": str, "sources": [str], "query_type": str, "retry_count": int }`
- Returns HTTP 422 for missing/empty `question`
- Completes in under 15 seconds on Groq free tier (typical: 3–8s)

---

### 1.9 API: `GET /documents`

**Done looks like:**
- Returns a list of all unique source documents currently stored in ChromaDB
- Response: `{ "documents": [{ "source": str, "chunk_count": int }] }`
- Returns empty list (not 404) if no documents have been ingested

---

### 1.10 API: `POST /feedback`

**Done looks like:**
- Accepts `{ "question": str, "answer": str, "rating": "up" | "down", "comment": str (optional) }`
- Appends a JSON record with timestamp to `feedback.jsonl`
- Returns `{ "status": "recorded" }`
- Does **not** influence retrieval or ranking (logging only)

---

## 2. Non-Functional Requirements

| Concern | Requirement |
|---|---|
| **Error handling** | All nodes catch exceptions and surface them as HTTP 500 with a message; graph never silently swallows errors |
| **Input validation** | FastAPI Pydantic request models validate all inputs; empty strings rejected at API layer |
| **Response format** | All endpoints return JSON; consistent envelope `{ "answer", "sources", ... }` |
| **Latency** | `/query` target < 15s end-to-end on Groq free tier; `/ingest` can be slow (offline operation) |
| **Idempotency** | Re-ingesting the same file produces the same ChromaDB state (no duplicate chunks) |
| **Reproducibility** | `corpus/` files are committed to the repo; anyone can clone + ingest + query with no external data fetch |
| **Config** | All secrets (Groq API key) and tunables (k, retry limit, chunk size) in `.env` / `config.py`; never hardcoded |
| **Logging** | Each node logs entry/exit and key state values at DEBUG level using Python `logging` |

---

## 3. Out of Scope (2-day limit)

- **Authentication / API keys** on FastAPI endpoints — no auth middleware
- **Multi-user session isolation** — `session_id` is accepted but not used for memory
- **Conversation memory** — each `/query` call is stateless; no chat history passed to LLM
- **Web search fallback** — fallback is always "I don't know", not a live search
- **Reranking** — no cross-encoder or MMR reranking on retrieved chunks
- **Streaming responses** — `/query` returns complete answer, no SSE/WebSocket
- **UI** (Streamlit/Gradio) — API only; curl/Postman is sufficient for demo
- **Hallucination check node** — listed as bonus; only added if core is complete with time remaining
- **Feedback influencing retrieval** — feedback is append-only logging
- **Containerization** — no Docker; plain `pip install -r requirements.txt` setup
- **Evaluation harness** — no automated RAG eval (RAGAS, etc.)
