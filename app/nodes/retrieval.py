"""
app/nodes/retrieval.py

Node 2: Retrieval
─────────────────
Reads  : state["rewritten_query"]
Writes : state["retrieved_docs"]

What it does:
  Embeds the rewritten query using the same model used at ingestion time,
  then queries ChromaDB for the top-k most similar chunks.

  Each result is returned as a dict with four keys:
    content       — the raw chunk text
    source        — filename (e.g. "path_params.md")
    chunk_index   — position of this chunk within its source file
    score         — cosine distance from ChromaDB (lower = more similar)

  If ChromaDB returns 0 results (empty corpus or no match at all),
  retrieved_docs is set to [] and document_grading will handle it.
"""

import logging

from app.config import TOP_K
from app.dependencies import get_collection, get_embedder
from app.state import RAGState

logger = logging.getLogger(__name__)


def retrieval_node(state: RAGState) -> dict:
    """
    LangGraph node function.  Embeds the query and performs vector search.
    Returns {"retrieved_docs": [...]} to be merged into state.
    """
    query = state["rewritten_query"]
    logger.debug(f"[retrieval] entry | query='{query}'")

    # Embed the query — uses the singleton embedder (no re-load cost)
    embedder = get_embedder()
    query_vector = embedder.embed_query(query)

    # Query ChromaDB — n_results capped at collection size to avoid errors
    collection = get_collection()
    total_in_db = collection.count()

    if total_in_db == 0:
        logger.warning("[retrieval] ChromaDB collection is empty — run ingestion first")
        return {"retrieved_docs": []}

    n = min(TOP_K, total_in_db)
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=n,
        include=["documents", "metadatas", "distances"],
    )

    # Unpack ChromaDB's nested list format into a flat list of dicts
    retrieved_docs = []
    for doc_text, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        retrieved_docs.append({
            "content": doc_text,
            "source": metadata.get("source", "unknown"),
            "chunk_index": metadata.get("chunk_index", -1),
            "score": round(distance, 4),   # cosine distance; lower = more relevant
        })

    logger.debug(f"[retrieval] exit | {len(retrieved_docs)} chunks retrieved")
    return {"retrieved_docs": retrieved_docs}
