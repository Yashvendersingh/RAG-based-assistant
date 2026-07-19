# Tasks

Legend: `[CORE]` = must ship | `[BONUS]` = only if core is complete with time remaining

---

## Phase 1 — Project Setup & Ingestion Pipeline
*Goal: corpus is chunked, embedded, and queryable in ChromaDB before any LangGraph work starts.*

- [ ] `[CORE]` Create project structure: `corpus/`, `docs/`, `app/`, `app/nodes/`, `app/api/`
- [ ] `[CORE]` Create `requirements.txt` with pinned versions: `langchain`, `langgraph`, `chromadb`, `sentence-transformers`, `fastapi`, `uvicorn`, `groq`, `python-dotenv`
- [ ] `[CORE]` Create `.env.example` with `GROQ_API_KEY=` and `[CORE]` add `.env` to `.gitignore`
- [ ] `[CORE]` Create `app/config.py` — load all tunables from env: `GROQ_API_KEY`, `TOP_K=4`, `RETRY_LIMIT=2`, `CHUNK_SIZE=512`, `CHUNK_OVERLAP=64`, `CHROMA_PATH=./chroma_db`, `COLLECTION_NAME=docs`
- [ ] `[CORE]` Download 4–5 FastAPI docs pages as `.md` files into `corpus/` (e.g. `first_steps.md`, `path_params.md`, `query_params.md`, `request_body.md`, `dependencies.md`) — use raw GitHub URLs
- [ ] `[CORE]` Write `app/ingestion.py`: `load_documents(corpus_dir)` → list of LangChain `Document` objects with `source` metadata
- [ ] `[CORE]` Write `chunk_documents(docs)` in `app/ingestion.py` using `RecursiveCharacterTextSplitter(chunk_size=512, chunk_overlap=64, separators=["\n## ", "\n### ", "\n\n", "\n", " "])`
- [ ] `[CORE]` Write `embed_and_store(chunks)` in `app/ingestion.py`: init `SentenceTransformerEmbeddings("all-MiniLM-L6-v2")`, upsert into ChromaDB with ID = `{source}_{chunk_index}`
- [ ] `[CORE]` Verify ingestion manually: run `python -m app.ingestion` and confirm chunk count printed to console matches expected (~40–60 chunks for 5 docs)

---

## Phase 2 — LangGraph Nodes & State Schema
*Goal: each node works correctly in isolation before wiring the graph.*

- [ ] `[CORE]` Define `RAGState` TypedDict in `app/state.py` with all fields from design.md: `original_question`, `session_id`, `rewritten_query`, `query_type`, `retrieved_docs`, `graded_docs`, `all_irrelevant`, `retry_count`, `final_answer`, `sources_used`
- [ ] `[CORE]` Write `app/nodes/query_analysis.py`: Groq LLM call to rewrite query + classify type; return `{"rewritten_query": ..., "query_type": ..., "retry_count": new_count}`; test with a sample question
- [ ] `[CORE]` Write `app/nodes/retrieval.py`: load ChromaDB collection, similarity search with `TOP_K`, return `{"retrieved_docs": [...]}`; test with a rewritten query, confirm 4 chunks returned
- [ ] `[CORE]` Write `app/nodes/document_grading.py`: loop over `retrieved_docs`, call Groq LLM once per chunk with a binary relevance prompt, collect relevant chunks; return `{"graded_docs": [...], "all_irrelevant": bool}`; test with a clearly irrelevant query (expect `all_irrelevant=True`)
- [ ] `[CORE]` Write `app/nodes/generation.py`: build context string from `graded_docs`, call Groq LLM with citation instruction, return `{"final_answer": ..., "sources_used": [...]}`; test with 2–3 graded chunks
- [ ] `[CORE]` Write `app/nodes/fallback.py`: no LLM call, return fixed `{"final_answer": "I don't have enough information...", "sources_used": []}`

---

## Phase 3 — Graph Assembly, Conditional Routing & Retry Logic
*Goal: the full LangGraph graph runs end-to-end with correct retry behavior.*

- [ ] `[CORE]` Write `app/graph.py`: create `StateGraph(RAGState)`, add all 5 nodes, add linear edges `START → query_analysis → retrieval → document_grading`
- [ ] `[CORE]` Write `grade_router(state) -> str` in `app/graph.py`: returns `"generate"` / `"retry"` / `"fallback"` per design.md logic; add `add_conditional_edges("document_grading", grade_router, {"generate": "generation", "retry": "query_analysis", "fallback": "fallback"})`
- [ ] `[CORE]` Add edges `generation → END` and `fallback → END`; compile graph with `graph.compile()`
- [ ] `[CORE]` Test happy path: invoke graph with a question that has relevant docs → confirm `final_answer` is populated and `retry_count == 0`
- [ ] `[CORE]` Test retry path: invoke graph with a nonsense question → confirm `retry_count` reaches 2 and `final_answer` is the fallback string (add a print/log of state at each node to verify the loop)
- [ ] `[CORE]` Test retry-then-succeed: manually mock grading to fail on attempt 1, pass on attempt 2 → confirm `retry_count == 1` and a real answer is returned

---

## Phase 4 — FastAPI Wrapper
*Goal: all 4 endpoints work correctly and return the specified response shapes.*

- [ ] `[CORE]` Write `app/api/models.py`: Pydantic request/response models for all 4 endpoints (`QueryRequest`, `QueryResponse`, `IngestRequest`, `IngestResponse`, `DocumentsResponse`, `FeedbackRequest`, `FeedbackResponse`)
- [ ] `[CORE]` Write `app/api/routes.py`: `POST /query` — build initial state dict, invoke compiled graph, return `QueryResponse`
- [ ] `[CORE]` Write `POST /ingest` in `app/api/routes.py`: call `embed_and_store(chunk_documents(load_documents(corpus_dir)))`, return counts
- [ ] `[CORE]` Write `GET /documents` in `app/api/routes.py`: query ChromaDB for distinct sources + counts, return list
- [ ] `[CORE]` Write `POST /feedback` in `app/api/routes.py`: append JSON record with `timestamp` to `feedback.jsonl`, return `{"status": "recorded"}`
- [ ] `[CORE]` Write `app/main.py`: create FastAPI app, include router, add startup event to load ChromaDB client and compiled graph into app state (so they're not re-initialized per request)
- [ ] `[CORE]` Run `uvicorn app.main:app --reload` and test all 4 endpoints with curl or the auto-generated `/docs` Swagger UI

---

## Phase 5 — README & Polish
*Goal: repo is presentable, reproducible, and grader-friendly.*

- [ ] `[CORE]` Write `README.md` with sections: Overview, Architecture diagram (ASCII is fine), Setup instructions (`pip install`, `.env` setup, ingest command), Example requests/responses for all 4 endpoints, Design tradeoffs (copy key rows from design.md tradeoffs table)
- [ ] `[CORE]` Add ASCII or Mermaid graph diagram showing the LangGraph flow with the conditional edge and retry loop clearly labeled
- [ ] `[CORE]` Confirm `corpus/` files are committed, `.env` is gitignored, `chroma_db/` is gitignored
- [ ] `[CORE]` Final end-to-end smoke test: fresh clone → `pip install` → `POST /ingest` → `POST /query` (happy path) → `POST /query` (nonsense question, triggers fallback) → `POST /feedback`

---

## Phase 6 — Bonus (only if Phase 1–5 are complete)

- [ ] `[BONUS]` **Hallucination check node**: after `generation`, add a new node `hallucination_check` that asks the LLM "is this answer fully supported by the provided context? yes/no"; if "no", route back to generation with a stricter prompt or route to fallback; add to graph as a second conditional edge
- [ ] `[BONUS]` Add `hallucination_flag: bool` to `RAGState`; update `QueryResponse` to include it
- [ ] `[BONUS]` **Streamlit UI**: single-file `ui.py` with a text input, submit button, answer display, and source list; calls `/query` via `requests`; only start this if hallucination check is done and tested
