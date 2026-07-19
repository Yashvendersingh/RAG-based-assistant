"""
app/dependencies.py

Singleton accessors for the two expensive resources:
  - SentenceTransformer embedding model  (~90 MB, slow to load)
  - ChromaDB persistent client + collection

Both are initialised lazily on first access and then reused for the lifetime
of the process.  Nodes import get_collection() / get_embedder() rather than
constructing their own instances, so the model is never loaded twice.
"""

import logging

import chromadb
from langchain_huggingface import HuggingFaceEmbeddings

from app.config import CHROMA_PATH, COLLECTION_NAME, EMBEDDING_MODEL

logger = logging.getLogger(__name__)

# Module-level singletons — None until first call
_embedder: HuggingFaceEmbeddings | None = None
_chroma_collection = None


def get_embedder() -> HuggingFaceEmbeddings:
    """Return the shared embedding model, loading it on first call."""
    global _embedder
    if _embedder is None:
        logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        _embedder = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": "cpu"},
        )
    return _embedder


def get_collection():
    """Return the shared ChromaDB collection, opening it on first call."""
    global _chroma_collection
    if _chroma_collection is None:
        logger.info(f"Opening ChromaDB at {CHROMA_PATH}, collection='{COLLECTION_NAME}'")
        client = chromadb.PersistentClient(path=CHROMA_PATH)
        _chroma_collection = client.get_or_create_collection(name=COLLECTION_NAME)
    return _chroma_collection
