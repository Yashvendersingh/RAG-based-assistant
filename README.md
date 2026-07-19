# RAG-Based Technical Documentation Assistant

> **Express Analytics — AI/ML Engineer Intern Take-Home Assignment**
> Built with Python · LangGraph · FastAPI · ChromaDB · Groq · Tavily

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Bonus Features Completed](#2-bonus-features-completed)
3. [Architecture](#3-architecture)
4. [Document Corpus](#4-document-corpus)
5. [Setup & Installation](#5-setup--installation)
6. [Running the Application](#6-running-the-application)
7. [API Reference & Example Requests](#7-api-reference--example-requests)
8. [Streamlit UI](#8-streamlit-ui)
9. [Running Tests](#9-running-tests)
10. [Thought Process & Architecture Reasoning](#10-thought-process--architecture-reasoning)
11. [Chunking & Embedding Strategy](#11-chunking--embedding-strategy)
12. [Design Decisions & Tradeoffs](#12-design-decisions--tradeoffs)
13. [What I Would Improve With More Time](#13-what-i-would-improve-with-more-time)
14. [Assumptions Made](#14-assumptions-made)
15. [Project Structure](#15-project-structure)

---

## 1. Project Overview

This system answers natural-language questions about FastAPI documentation using a **self-corrective RAG pipeline** orchestrated as a LangGraph `StateGraph`.

A user submits a question. The system:
1. Rewrites and classifies the query for better retrieval
2. Retrieves the top-4 most relevant chunks from a local ChromaDB vector store
3. Grades each chunk for relevance using an LLM — irrelevant chunks are discarded
4. If all chunks are irrelevant, rewrites the query and retries (up to 2 times)
5. If retries are exhausted, falls back to a live Tavily web search
6. Generates a cited answer grounded in the retrieved context
7. Verifies the answer for hallucinations before returning it

Every response includes inline source citations, a query type classification, retry count, hallucination check result, and a flag indicating whether web search was used.

---

## 2. Bonus Features Completed

All four optional bonus features from the assignment were implemented:

| Bonus Feature | Status | Implementation |
|---|---|---|
| Hallucination check | ✅ Done | Node 6 — LLM yes/no groundedness check before returning answer |
| Web search fallback | ✅ Done | Node 7 — Tavily API triggered after retry exhaustion |
| Simple UI | ✅ Done | Streamlit frontend at `ui.py` with metrics, citations, feedback |
| Conversation memory | — | Not implemented (stateless by design — see tradeoffs) |

---

## 3. Architecture

### Graph Flow

```
User Question
     │
     ▼
┌─────────────────────┐
│   Query Analysis    │  Rewrites query; classifies type (conceptual /
│      (Node 1)       │  how-to / troubleshooting / api-reference);
└────────┬────────────┘  increments retry_count on re-entry
         │
         ▼
┌─────────────────────┐
│     Retrieval       │  Embeds rewritten query → cosine search →
│      (Node 2)       │  top-4 chunks from ChromaDB
└────────┬────────────┘
         │
         ▼
┌─────────────────────┐
│  Document Grading   │  LLM grades each chunk: relevant / irrelevant
│      (Node 3)       │  Sets all_irrelevant flag
└────────┬────────────┘
         │
         ▼
  ┌──────┴──────────────────────────────────────┐
  │            grade_router  (Edge 1)           │
  └──┬──────────────────┬───────────────────┬───┘
     │                  │                   │
  relevant         irrelevant +        irrelevant +
     │             retries left        retry limit hit
     ▼                  │                   │
┌──────────┐       (loop back          ┌────────────┐
│Generation│        to Node 1)         │ Web Search │  Tavily API
│ (Node 4) │        retry_count++      │  (Node 7)  │
└────┬─────┘                           └─────┬──────┘
     │                                       │
     ▼                           ┌───────────┴──────────┐
┌──────────────────┐             │  web_search_router   │
│  Hallucination   │             │       (Edge 2)       │
│  Check (Node 6)  │             └──┬───────────────┬───┘
└────────┬─────────┘           results          no results
         │                         │                │
  ┌──────┴──────────┐              ▼                ▼
  │ hallucination_  │          Generation        Fallback
  │ router (Edge 3) │          (web path)        (Node 5)
  └──┬──────────┬───┘
     │          │
  grounded  hallucinated
     │          │
    END      Fallback
             (Node 5)
               │
              END
```

### Nodes

| # | Node | Responsibility |
|---|---|---|
| 1 | Query Analysis | Rewrites query for retrieval; classifies query type; increments `retry_count` on re-entry |
| 2 | Retrieval | Embeds rewritten query; queries ChromaDB for top-k chunks with cosine distance scores |
| 3 | Document Grading | LLM grades each chunk yes/no for relevance; sets `all_irrelevant` flag |
| 4 | Generation | Builds cited answer from graded chunks (vector path) or web results (web path) |
| 5 | Fallback | Returns fixed "I don't have enough information" response — no LLM call |
| 6 | Hallucination Check | LLM verifies answer is grounded in context; sets `hallucination_flag` |
| 7 | Web Search | Calls Tavily API after retry exhaustion; returns up to 4 results |

### Conditional Edges

| Edge | Fires After | Routing Logic |
|---|---|---|
| `grade_router` | Document Grading | `generate` if relevant chunks found; `retry` if irrelevant + retries remain; `web_search` if retry limit hit |
| `web_search_router` | Web Search | `generate` if results found; `fallback` if no results |
| `hallucination_router` | Hallucination Check | `pass` → END if grounded; `fail` → Fallback if hallucinated |

### State Schema (`RAGState`)

All data flows through a single `TypedDict`. No node holds private state.

```python
class RAGState(TypedDict):
    original_question:   str           # Raw user input — never mutated
    session_id:          Optional[str] # Reserved for future memory
    rewritten_query:     str           # Written by Node 1; doubles as retry-detection signal
    query_type:          str           # conceptual | how-to | troubleshooting | api-reference
    retrieved_docs:      list[dict]    # {content, source, chunk_index, score}
    graded_docs:         list[dict]    # Subset of retrieved_docs that passed grading
    all_irrelevant:      bool          # True → triggers retry or web search
    retry_count:         int           # Incremented by Node 1 on re-entry
    web_search_results:  list[dict]    # {title, url, snippet} from Tavily
    web_search_used:     bool          # Tells generation node which context path to use
    hallucination_flag:  bool          # True → answer discarded, fallback returned
    final_answer:        str           # Written by Node 4 or Node 5
    sources_used:        list[str]     # Filenames or URLs cited
```

---

## 4. Document Corpus

The `corpus/` directory contains 5 pages from the official FastAPI documentation, saved as Markdown:

| File | Topic | Chunks |
|---|---|---|
| `first_steps.md` | Hello World, app creation, path operations | 38 |
| `path_params.md` | Path parameters, type validation, enums | 24 |
| `query_params.md` | Query parameters, optional params, defaults | 13 |
| `request_body.md` | Pydantic models, request body declaration | 20 |
| `dependencies.md` | Dependency injection, `Depends()`, sub-dependencies | 27 |

**Total: 122 chunks stored in ChromaDB.**

The corpus is included directly in the repository — no fetch script needed. To re-ingest from scratch, delete the `chroma_db/` directory and run:

```bash
python -m app.ingestion
```

---

## 5. Setup & Installation

### Prerequisites

- Python 3.10+
- A [Groq](https://console.groq.com) API key — free tier, no credit card required
- A [Tavily](https://tavily.com) API key — free tier, 1,000 searches/month

### Step 1 — Clone the repository

```bash
git clone <your-repo-url>
cd "RAG based assistant"
```

### Step 2 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 3 — Configure environment variables

```bash
cp .env.example .env
```

Open `.env` and add your API keys:

```env
GROQ_API_KEY=gsk_your_groq_key_here
TAVILY_API_KEY=tvly-your_tavily_key_here
```

The remaining variables have sensible defaults — no changes needed for a standard run:

| Variable | Default | Description |
|---|---|---|
| `GROQ_MODEL` | `llama-3.1-8b-instant` | Groq LLM model |
| `TOP_K` | `4` | Chunks retrieved per query |
| `RETRY_LIMIT` | `2` | Max query rewrites before web search |
| `CHUNK_SIZE` | `512` | Characters per chunk |
| `CHUNK_OVERLAP` | `64` | Overlap between adjacent chunks |
| `CHROMA_PATH` | `./chroma_db` | ChromaDB persistence directory |
| `COLLECTION_NAME` | `docs` | ChromaDB collection name |

### Step 4 — Ingest the corpus

The `chroma_db/` directory is included in the repo with 122 pre-ingested chunks, so this step is only needed if you want to re-ingest from scratch:

```bash
python -m app.ingestion
```

Expected output:

```
INFO | Loaded: dependencies.md (8241 chars, title='Dependencies')
INFO | Loaded: first_steps.md  (...)
...
INFO | Total chunks produced: 122
INFO | Upserted 122 chunks into ChromaDB collection 'docs'

=== Ingestion Summary ===
  dependencies.md: 27 chunks
  first_steps.md:  38 chunks
  path_params.md:  24 chunks
  query_params.md: 13 chunks
  request_body.md: 20 chunks

Documents ingested : 5
Total chunks stored: 122
```

Re-running ingestion is safe — ChromaDB uses deterministic IDs (`{source}_{chunk_index}`) and upserts, so no duplicates are created.

---

## 6. Running the Application

### Start the FastAPI server

```bash
python -m uvicorn app.main:app --port 8000
```

Wait for this line before sending requests:

```
=== Startup complete — ready to serve requests ===
```

The server loads the embedding model, connects to ChromaDB, and compiles the LangGraph graph **once at startup**. All subsequent requests reuse these singletons — no cold-start cost per request.

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

### (Optional) Launch the Streamlit UI

In a second terminal:

```bash
python -m streamlit run ui.py
```

Opens at **http://localhost:8501**

---

## 7. API Reference & Example Requests

> **Windows / PowerShell users**: use `curl.exe` instead of `curl`.

---

### `POST /query`

Runs the full RAG pipeline for a natural-language question.

**Request:**
```bash
curl.exe -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"How do I declare path parameters in FastAPI?\"}"
```

**Response:**
```json
{
  "answer": "To declare path parameters in FastAPI, use curly braces in the path string and add a matching function parameter [source: path_params.md]:\n\n```python\n@app.get(\"/items/{item_id}\")\ndef read_item(item_id: int):\n    return {\"item_id\": item_id}\n```\n\nFastAPI automatically validates the type and returns a 422 error if the value cannot be coerced [source: path_params.md].",
  "sources": ["path_params.md"],
  "query_type": "how-to",
  "retry_count": 0,
  "hallucination_flag": false,
  "web_search_used": false
}
```

**Response fields:**

| Field | Type | Description |
|---|---|---|
| `answer` | string | Generated answer with inline `[source: ...]` citations |
| `sources` | string[] | Deduplicated list of source filenames or URLs |
| `query_type` | string | `conceptual` / `how-to` / `troubleshooting` / `api-reference` |
| `retry_count` | int | Number of query rewrites performed (`0` = answered on first try) |
| `hallucination_flag` | bool | `true` if hallucination detected — answer will be the fallback message |
| `web_search_used` | bool | `true` if Tavily web search was used instead of the vector store |

**Example — out-of-corpus question (triggers web search):**
```bash
curl.exe -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"What is the latest version of FastAPI?\"}"
```

```json
{
  "answer": "The latest version of FastAPI is 0.115.x [source: https://fastapi.tiangolo.com/release-notes/].",
  "sources": ["https://fastapi.tiangolo.com/release-notes/"],
  "query_type": "api-reference",
  "retry_count": 2,
  "hallucination_flag": false,
  "web_search_used": true
}
```

---

### `POST /ingest`

Loads, chunks, embeds, and stores documents from a directory into ChromaDB.

```bash
curl.exe -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d "{\"corpus_dir\": \"corpus\"}"
```

**Response:**
```json
{
  "documents_ingested": 5,
  "chunks_stored": 122
}
```

---

### `GET /documents`

Lists all documents currently stored in ChromaDB with their chunk counts.

```bash
curl.exe http://localhost:8000/documents
```

**Response:**
```json
{
  "documents": [
    {"source": "dependencies.md", "chunk_count": 27},
    {"source": "first_steps.md",  "chunk_count": 38},
    {"source": "path_params.md",  "chunk_count": 24},
    {"source": "query_params.md", "chunk_count": 13},
    {"source": "request_body.md", "chunk_count": 20}
  ]
}
```

---

### `POST /feedback`

Submits a thumbs up/down rating for an answer. Appended to `feedback.jsonl`.

```bash
curl.exe -X POST http://localhost:8000/feedback \
  -H "Content-Type: application/json" \
  -d "{\"question\": \"How do I use path params?\", \"answer\": \"Use curly braces.\", \"rating\": \"up\", \"comment\": \"Clear and concise\"}"
```

**Response:**
```json
{"status": "recorded"}
```

Each record in `feedback.jsonl` looks like:
```json
{"timestamp": "2025-01-15T10:23:45+00:00", "question": "...", "answer": "...", "rating": "up", "comment": "Clear and concise"}
```

---

## 8. Streamlit UI

Run `python -m streamlit run ui.py` alongside the API server.

Features:
- **Sidebar**: one-click corpus ingestion + live document browser showing chunk counts per file
- **Q&A panel**: question input, answer display with source citations rendered as markdown
- **Metrics row**: query type · retry count · sources used · hallucination check result
- **Web search badge**: displayed when Tavily was used instead of the vector store
- **Feedback buttons**: 👍 / 👎 per answer, posted to `POST /feedback`

---

## 9. Running Tests

```bash
# Node isolation tests — tests each node independently (requires GROQ_API_KEY)
python -m tests.test_phase2

# End-to-end graph tests — full pipeline with real LLM calls (requires ingested corpus)
python -m tests.test_phase3
```

---

## 10. Thought Process & Architecture Reasoning

### Why self-corrective RAG instead of naive RAG?

A naive pipeline (retrieve → generate) fails silently when retrieved chunks are irrelevant — the LLM either hallucinates or produces a vague non-answer with no recovery attempt. The self-corrective pattern (CRAG) adds a grading step that detects this failure mode and triggers a corrective action: rewrite the query and retry. This makes the system meaningfully more robust with minimal added complexity.

### Why LangGraph over a plain LangChain chain?

The retry loop and three conditional branches (grade → retry/web_search/generate, hallucination → pass/fail) are fundamentally graph problems, not chain problems. With a plain chain, I would need to implement manual state management, loop detection, and conditional dispatch in Python — essentially reimplementing a graph. LangGraph makes the control flow explicit, visualisable, and easy to extend with new nodes or edges.

### Graph-first design

I designed the graph topology on paper before writing any code, then implemented each node as a pure function `(state: RAGState) -> dict`. This separation means:
- Each node can be unit-tested in isolation without running the full graph
- The graph itself contains zero business logic — it is purely wiring
- Adding a new node (e.g. a reranker) requires touching only `graph.py`

### State as the single source of truth

All data flows through `RAGState`. No node stores state in instance variables or module-level globals (the singleton embedder and ChromaDB client are infrastructure, not business state). The full execution trace is visible in the final state dict, which makes debugging straightforward — you can print the state after any node and see exactly what happened.

### Retry detection without an extra flag

Rather than adding an `is_retry: bool` field, retry detection is implicit: if `rewritten_query` is already set when `query_analysis_node` runs, it must be a re-entry. This keeps the state schema minimal and avoids a field that is only meaningful to one node.

### Web search as a last resort

Web search fires only after the vector store has been exhausted (all retries failed). The vector store is authoritative for the corpus — web results may be outdated, off-topic, or lower quality. Tavily is a safety net, not a parallel retrieval path.

### Hallucination check leniency

The hallucination check prompt is deliberately lenient: it only flags answers that contain claims *clearly absent* from the context. Minor paraphrasing and reasonable inferences are allowed. This avoids false positives where a correct, well-phrased answer gets discarded because it doesn't quote the source verbatim.

---

## 11. Chunking & Embedding Strategy

### Chunking

**Splitter**: `RecursiveCharacterTextSplitter` with markdown-aware separators in priority order:

```python
separators = ["\n## ", "\n### ", "\n\n", "\n", " "]
```

The splitter tries each separator in order — it first attempts to break at `##` section boundaries, then `###` subsections, then paragraph breaks, then line breaks, then word boundaries. This keeps semantically related content together: a code example and its explanation stay in the same chunk rather than being split mid-example.

**Why 512 characters?**
- Large enough to hold a complete code example plus its surrounding explanation (~80–120 tokens)
- Small enough that each chunk covers roughly one concept, not an entire section
- The top-4 chunks at 512 chars each fit comfortably within the LLM's context window

**Why 64-character overlap?**
- Prevents losing context at chunk boundaries (a sentence that starts in one chunk and ends in the next)
- 64 chars ≈ 1 sentence — enough to preserve continuity without duplicating too much content

**Chunk IDs**: deterministic `{source}_{chunk_index}` — enables idempotent re-ingestion via ChromaDB upsert. Running ingestion twice on the same corpus produces the same database state.

### Embedding

**Model**: `all-MiniLM-L6-v2` (sentence-transformers, runs locally)

| Property | Value |
|---|---|
| Dimensions | 384 |
| Training data | 1B+ sentence pairs |
| Inference time | ~50ms on CPU |
| Cost | Free — no API key, no rate limits |

**Why not a larger model?** The corpus is technical English documentation with standard vocabulary. MiniLM's 384-dimensional space is sufficient to distinguish "path parameters" from "query parameters" from "request body" — the primary retrieval challenge in this corpus. A larger model (e.g. `text-embedding-3-small`) would improve recall on edge cases but adds API cost, latency, and a dependency on an external service.

**Similarity metric**: cosine distance (ChromaDB default). Lower score = more similar. The retrieval node returns the raw distance score in `retrieved_docs` for observability.

---

## 12. Design Decisions & Tradeoffs

| Decision | What I chose | What I'd choose with more time |
|---|---|---|
| State schema | `TypedDict` — zero boilerplate, native LangGraph pattern | `Pydantic BaseModel` for runtime field validation |
| LLM provider | Groq `llama-3.1-8b-instant` — ~200 tok/s, generous free tier | Keep Groq but add fallback to Gemini Flash if rate-limited |
| Embeddings | Local `all-MiniLM-L6-v2` — no cost, no latency, no API key | `text-embedding-3-small` for better recall on technical jargon |
| Vector store | ChromaDB — single-node, no server, simple Python API | Pinecone or Weaviate for production multi-user scale |
| Grading | Binary yes/no per chunk — deterministic, `max_tokens=5` | Confidence score (0–1) for soft filtering of borderline chunks |
| Retry strategy | Rewrite query and re-retrieve | Also expand `k` or lower similarity threshold on retry |
| Web search | Tavily (4 results) | Rerank web results with a cross-encoder before generation |
| Hallucination check | Post-generation LLM call (same model) | Dedicated NLI model — faster, cheaper, no conflict of interest |
| Memory | Stateless — each request is independent | Add `chat_history` to state, pass last N turns to generation |
| Feedback | Append-only JSONL log | Feed into a reranker or fine-tuning loop |
| Grading parallelism | Sequential — one LLM call per chunk | `asyncio.gather` to run all 4 grading calls in parallel (~75% latency reduction) |

---

## 13. What I Would Improve With More Time

1. **Async grading**: the grading node makes 4 sequential LLM calls. Running them with `asyncio.gather` would cut grading latency by ~75% — the single highest-impact performance improvement.

2. **Confidence-scored grading**: replace binary yes/no with a 0–1 relevance score and filter by threshold. This handles "partially relevant" chunks better than a hard yes/no cutoff.

3. **Cross-encoder reranking**: after retrieval, use `ms-marco-MiniLM-L-6-v2` to reorder chunks by relevance before grading. This improves precision without changing the embedding model.

4. **Conversation memory**: add `chat_history: list[dict]` to `RAGState` and pass the last N turns to the generation prompt. This would support follow-up questions like "what about the second parameter?".

5. **NLI-based hallucination check**: replace the LLM-based check with a dedicated Natural Language Inference model (e.g. `cross-encoder/nli-deberta-v3-small`). Faster, cheaper, and avoids asking the same model that generated the answer to evaluate it.

6. **Streaming responses**: use FastAPI's `StreamingResponse` with Groq's streaming API to stream tokens to the UI, reducing perceived latency from ~3s to near-instant first token.

7. **Feedback-driven improvement**: use `feedback.jsonl` to identify consistently low-rated questions, then add targeted documents or tune chunking for those topics.

8. **Expand the corpus**: the current 5-page corpus is intentionally narrow. Adding the full FastAPI documentation (~100 pages) would dramatically reduce web search fallback frequency.

---

## 14. Assumptions Made

- **Corpus scope**: the system is designed for FastAPI documentation. Out-of-scope questions trigger the web search fallback or the "I don't know" response — this is intentional behaviour, not a bug.
- **Single-user, local deployment**: no authentication, rate limiting, or multi-tenancy. The ChromaDB client is a single `PersistentClient` shared across requests via FastAPI's `app.state`.
- **Groq free tier**: `llama-3.1-8b-instant` was chosen because `llama3-8b-8192` was decommissioned by Groq during development. The system is designed around Groq's free-tier rate limits.
- **English-only**: all prompts (query analysis, grading, generation, hallucination check) are in English. Non-English queries will be processed but quality may be lower.
- **Feedback is advisory**: `feedback.jsonl` is append-only and does not currently influence retrieval, ranking, or generation. It is a data collection mechanism for future improvement.
- **`chroma_db/` is committed**: the pre-ingested vector store is included in the repository so reviewers can run the API immediately without running ingestion first.

---

## 15. Project Structure

```
RAG based assistant/
├── app/
│   ├── api/
│   │   ├── models.py              # Pydantic request/response schemas
│   │   └── routes.py              # All 4 FastAPI endpoint handlers
│   ├── nodes/
│   │   ├── query_analysis.py      # Node 1: query rewrite + classification
│   │   ├── retrieval.py           # Node 2: ChromaDB vector search
│   │   ├── document_grading.py    # Node 3: per-chunk LLM relevance grading
│   │   ├── generation.py          # Node 4: cited answer generation
│   │   ├── fallback.py            # Node 5: "I don't know" — no LLM call
│   │   ├── hallucination_check.py # Node 6: groundedness verification
│   │   └── web_search.py          # Node 7: Tavily web search fallback
│   ├── config.py                  # All tunables loaded from .env
│   ├── dependencies.py            # Singleton embedder + ChromaDB client
│   ├── graph.py                   # LangGraph StateGraph + 3 conditional edges
│   ├── ingestion.py               # load → chunk → embed → store pipeline
│   ├── main.py                    # FastAPI app + lifespan startup hook
│   └── state.py                   # RAGState TypedDict definition
├── corpus/                        # 5 FastAPI documentation pages (.md)
│   ├── dependencies.md
│   ├── first_steps.md
│   ├── path_params.md
│   ├── query_params.md
│   └── request_body.md
├── chroma_db/                     # Pre-ingested ChromaDB vector store (122 chunks)
├── tests/
│   ├── test_phase2.py             # Node isolation tests
│   └── test_phase3.py             # End-to-end graph tests
├── docs/
│   ├── design.md
│   ├── requirements.md
│   └── tasks.md
├── ui.py                          # Streamlit frontend
├── feedback.jsonl                 # Append-only feedback log
├── .env                           # Your API keys (not committed)
├── .env.example                   # Template — copy to .env
├── requirements.txt
└── README.md
```
