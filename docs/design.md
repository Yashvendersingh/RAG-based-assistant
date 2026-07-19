# Design

## 1. LangGraph State Schema

```python
from typing import TypedDict, Optional

class RAGState(TypedDict):
    # --- Input ---
    original_question: str        # Raw user question. Written by: graph entry. Read by: query_analysis.
    session_id: Optional[str]     # Optional caller-provided ID. Written by: graph entry. Read by: nowhere (reserved).

    # --- Query Analysis outputs ---
    rewritten_query: str          # Expanded/clarified query for retrieval. Written by: query_analysis. Read by: retrieval.
    query_type: str               # One of: conceptual | how-to | troubleshooting | api-reference.
                                  # Written by: query_analysis. Read by: generation (included in prompt context).

    # --- Retrieval outputs ---
    retrieved_docs: list[dict]    # Top-k chunks from ChromaDB. Each dict: {content, source, chunk_index, score}.
                                  # Written by: retrieval. Read by: document_grading.

    # --- Grading outputs ---
    graded_docs: list[dict]       # Subset of retrieved_docs that passed grading (relevant only).
                                  # Written by: document_grading. Read by: generation.
    all_irrelevant: bool          # True if graded_docs is empty. Written by: document_grading.
                                  # Read by: conditional edge router.

    # --- Retry control ---
    retry_count: int              # Number of rewrite+re-retrieve attempts so far. Starts at 0.
                                  # Written by: conditional edge router (incremented before re-routing).
                                  # Read by: conditional edge router (checked against limit).

    # --- Final outputs ---
    final_answer: str             # The answer returned to the user. Written by: generation OR fallback.
    sources_used: list[str]       # Source filenames cited. Written by: generation OR fallback.
```

**Design notes:**
- `retry_count` starts at `0` in the initial state constructed by the API layer before graph invocation.
- The conditional edge router is the **only** place that increments `retry_count` — never inside a node — keeping the counter logic in one place.
- `all_irrelevant` is a plain bool rather than deriving it from `len(graded_docs) == 0` inside the router, so the router function stays a pure switch with no logic of its own.
- `session_id` is in state for forward-compatibility with conversation memory (bonus) but no node reads it in the core implementation.

---

## 2. Graph Structure

### 2.1 Nodes

| Node name | Responsibility |
|---|---|
| `query_analysis` | Rewrite query, classify type |
| `retrieval` | Vector search → top-k chunks |
| `document_grading` | Grade each chunk, set `all_irrelevant` |
| `generation` | LLM answer with citations |
| `fallback` | Return "I don't know", no LLM call |

### 2.2 Edges

```
START
  └─► query_analysis
        └─► retrieval
              └─► document_grading
                    └─► [conditional edge: grade_router]
                              ├─ "generate"  ──► generation ──► END
                              ├─ "retry"     ──► query_analysis  (loop back)
                              └─ "fallback"  ──► fallback ──► END
```

### 2.3 Conditional Edge: `grade_router`

```python
def grade_router(state: RAGState) -> str:
    if not state["all_irrelevant"]:
        return "generate"
    if state["retry_count"] < 2:
        return "retry"
    return "fallback"
```

This function is passed to `graph.add_conditional_edges("document_grading", grade_router, {...})`.

### 2.4 Retry Counter — Exact Mechanics

The counter is incremented **inside the `query_analysis` node** on re-entry, not in the router, to keep the router a pure string-returning function:

```
First call:  retry_count = 0  →  grade_router returns "retry"  →  query_analysis runs again
             query_analysis increments retry_count to 1, rewrites query differently
Second call: retry_count = 1  →  grade_router returns "retry"  →  query_analysis runs again
             query_analysis increments retry_count to 2, rewrites query differently
Third call:  retry_count = 2  →  grade_router returns "fallback"  →  fallback node runs
```

Wait — this creates a conflict: the router checks `retry_count` *before* the node increments it. The cleaner approach (used here) is:

- Router checks `retry_count >= 2` → fallback
- Router returns `"retry"` → routes to `query_analysis`
- `query_analysis` node increments `retry_count` at the **top** of its function body on every call after the first (detected by checking `retry_count > 0` or simply always incrementing since initial value is 0 and first call is not a retry)

**Simplest correct implementation:**

```python
def query_analysis_node(state: RAGState) -> dict:
    # Increment on every call; first call goes 0→1 but router checks BEFORE this node runs
    # So: router sees 0 → "retry" → node makes it 1; router sees 1 → "retry" → node makes it 2;
    # router sees 2 → "fallback" (node never runs a third time for retry path)
    new_count = state["retry_count"] + 1 if state.get("rewritten_query") else 0
    # ^ only increment if this is a re-entry (rewritten_query already exists from prior run)
    ...
    return {"rewritten_query": ..., "query_type": ..., "retry_count": new_count}
```

This gives exactly 2 retry attempts before fallback, matching the requirement.

---

## 3. Chunking Strategy

### Decision

| Parameter | Value | Reasoning |
|---|---|---|
| **Splitter** | `RecursiveCharacterTextSplitter` | Respects natural boundaries: tries `\n\n`, then `\n`, then ` `. Better than fixed-size for prose + code mixed docs. |
| **Chunk size** | `512` tokens (~400 words) | Technical docs have dense information. 512 is large enough to contain a complete explanation or code example, small enough to stay focused for grading. |
| **Overlap** | `64` tokens | Prevents context loss at chunk boundaries (e.g. a code block that starts near the end of one chunk). 64 is ~12% of chunk size — standard for technical content. |
| **Separators** | `["\n## ", "\n### ", "\n\n", "\n", " "]` | Prioritizes splitting at markdown headers first, preserving section coherence. A chunk about "Path Parameters" won't bleed into "Query Parameters". |

### Why not smaller chunks (128–256)?
Code blocks in FastAPI docs can be 20–40 lines. A 256-token chunk would split mid-example, making the chunk useless for answering "how do I do X" questions.

### Why not larger chunks (1024+)?
Grading becomes unreliable — the LLM grades the whole chunk relevant if *any* sentence matches, diluting answer quality. Also increases token cost per grading call.

### Metadata stored per chunk
```python
{
    "source": "path_params.md",       # filename
    "doc_title": "Path Parameters",   # first H1/H2 of the file
    "chunk_index": 3,                 # position within source file
}
```

---

## 4. Vector Store & Embedding Model

### ChromaDB
- **Persistence**: `chromadb.PersistentClient(path="./chroma_db")` — survives process restarts
- **Collection**: single collection named `"docs"`
- **ID strategy**: `f"{source_filename}_{chunk_index}"` — enables idempotent re-ingestion (upsert by ID)

### Embedding Model: `all-MiniLM-L6-v2`
- 384-dimensional embeddings, runs on CPU in ~50ms per chunk
- No API key, no rate limits, deterministic output
- Quality: sufficient for semantic similarity on a 3–5 doc corpus; not production-grade but appropriate for this scope
- Loaded once at startup, reused across requests (not re-instantiated per query)

### Why not OpenAI `text-embedding-3-small`?
Requires API key + billing, adds latency per query, and the quality delta is negligible for a small closed corpus.

---

## 5. API Contract

### `POST /query`

**Request:**
```json
{
  "question": "How do I declare path parameters in FastAPI?",
  "session_id": "abc123"
}
```

**Response `200`:**
```json
{
  "answer": "In FastAPI, path parameters are declared using curly braces in the path string... [source: path_params.md]",
  "sources": ["path_params.md"],
  "query_type": "how-to",
  "retry_count": 0
}
```

**Response `422`:** FastAPI default validation error for missing/empty `question`.

---

### `POST /ingest`

**Request:**
```json
{
  "corpus_dir": "corpus"
}
```

**Response `200`:**
```json
{
  "documents_ingested": 4,
  "chunks_stored": 47
}
```

**Response `400`:** `{ "detail": "Directory not found: corpus" }`

---

### `GET /documents`

**Response `200`:**
```json
{
  "documents": [
    { "source": "path_params.md", "chunk_count": 12 },
    { "source": "query_params.md", "chunk_count": 9 }
  ]
}
```

---

### `POST /feedback`

**Request:**
```json
{
  "question": "How do I declare path parameters?",
  "answer": "Use curly braces in the path...",
  "rating": "up",
  "comment": "Clear and accurate"
}
```

**Response `200`:**
```json
{
  "status": "recorded"
}
```

---

## 6. Known Tradeoffs & Future Improvements

| Tradeoff | What was chosen | What I'd do with more time |
|---|---|---|
| **State schema** | `TypedDict` — less boilerplate, native LangGraph pattern | `Pydantic BaseModel` for runtime validation, better IDE support, and safer node contracts |
| **Grading granularity** | Binary relevant/irrelevant per chunk | Confidence score (0–1) enabling soft filtering and better routing decisions |
| **Retry strategy** | Rewrite query and re-retrieve | Also try expanding k, lowering similarity threshold, or query decomposition |
| **Embedding model** | Local `all-MiniLM-L6-v2` | `text-embedding-3-small` or a domain-tuned model for better recall on technical jargon |
| **Feedback** | Append-only JSONL log | Feed into a reranker or fine-tuning loop; use thumbs-down signals to flag bad chunks |
| **Single collection** | All docs in one ChromaDB collection | Per-document collections or metadata filtering for scoped retrieval |
| **No hallucination check** | Skipped for time | Add a post-generation node that asks the LLM "is this answer supported by the context?" — same grading pattern, one more node |
| **Stateless queries** | No conversation memory | Add `chat_history: list[dict]` to state, pass last N turns to generation prompt |
