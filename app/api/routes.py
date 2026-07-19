"""
app/api/routes.py

All 4 FastAPI route handlers.

Each handler is thin — it validates input (via Pydantic models), calls the
appropriate core function (graph, ingestion, ChromaDB, feedback log), and
returns the response model.  No business logic lives here.
"""

import json
import logging
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request

from app.api.models import (
    DocumentInfo,
    DocumentsResponse,
    FeedbackRequest,
    FeedbackResponse,
    IngestRequest,
    IngestResponse,
    QueryRequest,
    QueryResponse,
)
from app.ingestion import chunk_documents, embed_and_store, load_documents

logger = logging.getLogger(__name__)

router = APIRouter()

FEEDBACK_FILE = Path("feedback.jsonl")


# ── POST /query ───────────────────────────────────────────────────────────────

@router.post("/query", response_model=QueryResponse)
async def query(request: Request, body: QueryRequest):
    """
    Run the full RAG pipeline for a user question.

    Builds the initial LangGraph state, invokes the compiled graph
    (stored on app.state at startup), and returns the final answer.
    """
    # Retrieve the compiled graph from app state (set in main.py lifespan)
    rag_graph = request.app.state.rag_graph

    initial_state = {
        "original_question": body.question,
        "session_id": body.session_id,
        "rewritten_query": "",
        "query_type": "",
        "retrieved_docs": [],
        "graded_docs": [],
        "all_irrelevant": False,
        "retry_count": 0,
        "web_search_results": [],
        "web_search_used": False,
        "hallucination_flag": False,
        "final_answer": "",
        "sources_used": [],
    }

    logger.info(f"[/query] question='{body.question[:80]}'")

    try:
        result = rag_graph.invoke(initial_state)
    except Exception as e:
        logger.exception("[/query] graph invocation failed")
        raise HTTPException(status_code=500, detail=f"Graph error: {str(e)}")

    return QueryResponse(
        answer=result["final_answer"],
        sources=result["sources_used"],
        query_type=result.get("query_type", ""),
        retry_count=result["retry_count"],
        hallucination_flag=result.get("hallucination_flag", False),
        web_search_used=result.get("web_search_used", False),
    )


# ── POST /ingest ──────────────────────────────────────────────────────────────

@router.post("/ingest", response_model=IngestResponse)
async def ingest(body: IngestRequest):
    """
    Load, chunk, embed, and store documents from a corpus directory.

    Re-ingesting the same directory is safe — ChromaDB upserts by
    deterministic ID so no duplicates are created.
    """
    corpus_dir = body.corpus_dir
    logger.info(f"[/ingest] corpus_dir='{corpus_dir}'")

    if not Path(corpus_dir).exists():
        raise HTTPException(status_code=400, detail=f"Directory not found: {corpus_dir}")

    try:
        docs = load_documents(corpus_dir)
        chunks = chunk_documents(docs)
        total_chunks = embed_and_store(chunks)
    except Exception as e:
        logger.exception("[/ingest] ingestion failed")
        raise HTTPException(status_code=500, detail=f"Ingestion error: {str(e)}")

    return IngestResponse(
        documents_ingested=len(docs),
        chunks_stored=total_chunks,
    )


# ── GET /documents ────────────────────────────────────────────────────────────

@router.get("/documents", response_model=DocumentsResponse)
async def list_documents(request: Request):
    """
    Return all unique source documents stored in ChromaDB with chunk counts.

    Queries the collection metadata directly — no embeddings loaded.
    Returns an empty list (not 404) if nothing has been ingested yet.
    """
    collection = request.app.state.chroma_collection

    try:
        # get() with no filter returns all stored metadata
        result = collection.get(include=["metadatas"])
        metadatas = result.get("metadatas") or []
    except Exception as e:
        logger.exception("[/documents] ChromaDB query failed")
        raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")

    # Count chunks per source filename
    source_counts: Counter = Counter(
        m.get("source", "unknown") for m in metadatas
    )

    documents = [
        DocumentInfo(source=source, chunk_count=count)
        for source, count in sorted(source_counts.items())
    ]

    return DocumentsResponse(documents=documents)


# ── POST /feedback ────────────────────────────────────────────────────────────

@router.post("/feedback", response_model=FeedbackResponse)
async def feedback(body: FeedbackRequest):
    """
    Append a feedback record to feedback.jsonl (one JSON object per line).

    This is logging only — feedback does not influence retrieval or ranking.
    The file is created automatically on first write.
    """
    record = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "question": body.question,
        "answer": body.answer,
        "rating": body.rating,
        "comment": body.comment,
    }

    try:
        with FEEDBACK_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
    except Exception as e:
        logger.exception("[/feedback] write failed")
        raise HTTPException(status_code=500, detail=f"Feedback write error: {str(e)}")

    logger.info(f"[/feedback] recorded rating='{body.rating}'")
    return FeedbackResponse(status="recorded")
