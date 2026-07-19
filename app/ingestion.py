"""
app/ingestion.py

Three-step pipeline:
  1. load_documents()   — read .md/.txt files from corpus dir into LangChain Documents
  2. chunk_documents()  — split into overlapping chunks using markdown-aware splitter
  3. embed_and_store()  — embed with sentence-transformers and upsert into ChromaDB

Run directly to ingest the default corpus/:
    python -m app.ingestion
"""

import logging
import os
from pathlib import Path
from collections import Counter

import chromadb
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import SentenceTransformerEmbeddings

from app.config import (
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    CHROMA_PATH,
    COLLECTION_NAME,
    EMBEDDING_MODEL,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def load_documents(corpus_dir: str) -> list[Document]:
    """
    Read every .md and .txt file in corpus_dir.
    Returns a list of LangChain Document objects, one per file.
    Metadata stored: source (filename), doc_title (first H1/H2 line or filename).
    """
    corpus_path = Path(corpus_dir)
    if not corpus_path.exists():
        raise FileNotFoundError(f"Corpus directory not found: {corpus_dir}")

    docs = []
    for file_path in sorted(corpus_path.glob("**/*")):
        if file_path.suffix not in {".md", ".txt"}:
            continue

        text = file_path.read_text(encoding="utf-8")

        # Extract first heading as doc_title, fall back to filename stem
        doc_title = file_path.stem
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("#"):
                doc_title = stripped.lstrip("#").strip()
                break

        docs.append(Document(
            page_content=text,
            metadata={
                "source": file_path.name,
                "doc_title": doc_title,
            },
        ))
        logger.info(f"Loaded: {file_path.name} ({len(text)} chars, title='{doc_title}')")

    logger.info(f"Total documents loaded: {len(docs)}")
    return docs


def chunk_documents(docs: list[Document]) -> list[Document]:
    """
    Split each Document into overlapping chunks.

    Splitter choice: RecursiveCharacterTextSplitter
    - Tries separators in order: markdown headers first, then paragraphs, lines, words
    - This keeps section content together (a chunk about path params won't bleed
      into query params just because they're adjacent in the file)

    chunk_size=512, chunk_overlap=64:
    - 512 chars is large enough to hold a complete code example
    - 64-char overlap prevents losing context at chunk boundaries
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        # Prioritise splitting at markdown section boundaries first
        separators=["\n## ", "\n### ", "\n\n", "\n", " "],
    )

    chunks = []
    for doc in docs:
        split_docs = splitter.split_documents([doc])
        for idx, chunk in enumerate(split_docs):
            # Carry forward parent metadata and add chunk_index
            chunk.metadata["chunk_index"] = idx
            chunks.append(chunk)

        logger.info(f"{doc.metadata['source']} → {len(split_docs)} chunks")

    logger.info(f"Total chunks produced: {len(chunks)}")
    return chunks


def embed_and_store(chunks: list[Document]) -> int:
    """
    Embed each chunk with all-MiniLM-L6-v2 (local, no API key) and upsert
    into ChromaDB using a deterministic ID = '{source}_{chunk_index}'.

    Upsert (not insert) makes re-ingestion idempotent — running this twice
    on the same corpus produces the same DB state, no duplicates.

    Returns the total number of chunks stored.
    """
    # Load embedding model once — sentence-transformers runs on CPU locally
    logger.info(f"Loading embedding model: {EMBEDDING_MODEL}")
    embedder = SentenceTransformerEmbeddings(model_name=EMBEDDING_MODEL)

    # Persistent ChromaDB client — data survives process restarts
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    ids, texts, metadatas, embeddings = [], [], [], []

    for chunk in chunks:
        source = chunk.metadata["source"]
        chunk_index = chunk.metadata["chunk_index"]

        # Deterministic ID enables idempotent upsert
        chunk_id = f"{source}_{chunk_index}"

        # Embed the chunk text
        vector = embedder.embed_query(chunk.page_content)

        ids.append(chunk_id)
        texts.append(chunk.page_content)
        metadatas.append(chunk.metadata)
        embeddings.append(vector)

    # Upsert in one batch — ChromaDB overwrites existing IDs
    collection.upsert(
        ids=ids,
        documents=texts,
        metadatas=metadatas,
        embeddings=embeddings,
    )

    logger.info(f"Upserted {len(ids)} chunks into ChromaDB collection '{COLLECTION_NAME}'")
    return len(ids)


if __name__ == "__main__":
    """
    Manual verification entry point.
    Run: python -m app.ingestion
    Expected output: ~40-60 chunks for the default 5-doc corpus.
    """
    import sys

    corpus_dir = sys.argv[1] if len(sys.argv) > 1 else "corpus"
    logger.info(f"=== Starting ingestion from '{corpus_dir}' ===")

    docs = load_documents(corpus_dir)
    chunks = chunk_documents(docs)
    total = embed_and_store(chunks)

    # Summary breakdown by source
    source_counts = Counter(c.metadata["source"] for c in chunks)
    print("\n=== Ingestion Summary ===")
    for source, count in sorted(source_counts.items()):
        print(f"  {source}: {count} chunks")
    print(f"\nDocuments ingested : {len(docs)}")
    print(f"Total chunks stored: {total}")
