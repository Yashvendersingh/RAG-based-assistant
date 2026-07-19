"""
app/api/models.py

Pydantic request and response models for all 4 FastAPI endpoints.
FastAPI uses these for automatic input validation and OpenAPI docs generation.
"""

from typing import Optional
from pydantic import BaseModel, Field


# ── POST /query ───────────────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, description="The user's question")
    session_id: Optional[str] = Field(None, description="Optional session identifier")


class QueryResponse(BaseModel):
    answer: str
    sources: list[str]
    query_type: str
    retry_count: int
    hallucination_flag: bool
    web_search_used: bool


# ── POST /ingest ──────────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    corpus_dir: str = Field("corpus", description="Path to directory containing .md/.txt files")


class IngestResponse(BaseModel):
    documents_ingested: int
    chunks_stored: int


# ── GET /documents ────────────────────────────────────────────────────────────

class DocumentInfo(BaseModel):
    source: str
    chunk_count: int


class DocumentsResponse(BaseModel):
    documents: list[DocumentInfo]


# ── POST /feedback ────────────────────────────────────────────────────────────

class FeedbackRequest(BaseModel):
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)
    rating: str = Field(..., pattern="^(up|down)$", description="'up' or 'down'")
    comment: Optional[str] = None


class FeedbackResponse(BaseModel):
    status: str
