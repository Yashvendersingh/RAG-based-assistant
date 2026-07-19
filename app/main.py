"""
app/main.py

FastAPI application entry point.

The lifespan context manager runs at startup and shutdown:
  - Startup: loads the embedding model, opens ChromaDB, compiles the graph.
    These are stored on app.state so every request reuses them without
    re-initialising (avoids reloading the 90MB model on every /query call).
  - Shutdown: nothing to clean up (ChromaDB PersistentClient flushes on exit).

Run with:
    uvicorn app.main:app --reload
"""

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api.routes import router
from app.dependencies import get_collection, get_embedder
from app.graph import build_graph

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Startup: warm up all singletons and attach them to app.state.
    This runs once when uvicorn starts, not on every request.
    """
    logger.info("=== RAG Assistant starting up ===")

    # Load embedding model into memory (downloads on first run, cached after)
    app.state.embedder = get_embedder()
    logger.info("Embedding model ready")

    # Open ChromaDB persistent collection
    app.state.chroma_collection = get_collection()
    logger.info("ChromaDB collection ready")

    # Compile the LangGraph graph
    app.state.rag_graph = build_graph()
    logger.info("LangGraph graph compiled and ready")

    logger.info("=== Startup complete — ready to serve requests ===")
    yield
    # Shutdown (nothing to explicitly close)
    logger.info("=== RAG Assistant shutting down ===")


app = FastAPI(
    title="RAG Technical Documentation Assistant",
    description=(
        "A self-corrective RAG system built with LangGraph, FastAPI, "
        "ChromaDB, and Groq. Answers questions about FastAPI documentation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# Register all 4 route handlers
app.include_router(router)
