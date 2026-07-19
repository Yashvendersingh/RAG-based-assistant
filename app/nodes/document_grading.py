"""
app/nodes/document_grading.py

Node 3: Document Grading
────────────────────────
Reads  : state["retrieved_docs"], state["rewritten_query"]
Writes : state["graded_docs"], state["all_irrelevant"]

What it does:
  For each retrieved chunk, asks the Groq LLM a single yes/no question:
  "Is this chunk relevant to the query?"

  Chunks that pass (answer = "yes") are collected into graded_docs.
  If no chunks pass, all_irrelevant is set to True, which triggers the
  conditional edge to either retry or fall back.

  One LLM call per chunk keeps the prompt small and the grading precise.
  A single large prompt with all chunks would let one relevant sentence
  make the whole batch pass — defeating the purpose of grading.
"""

import logging

from groq import Groq

from app.config import GROQ_API_KEY, GROQ_MODEL
from app.state import RAGState

logger = logging.getLogger(__name__)

_groq = Groq(api_key=GROQ_API_KEY)

_SYSTEM_PROMPT = """You are a relevance grader for a technical documentation retrieval system.

Given a user query and a document chunk, decide if the chunk contains information
that is useful for answering the query.

Reply with a single word: yes or no.
No explanation. No punctuation. Just: yes  or  no"""


def _grade_chunk(query: str, chunk_content: str) -> bool:
    """Call the LLM to grade one chunk. Returns True if relevant."""
    response = _groq.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": f"Query: {query}\n\nChunk:\n{chunk_content}"},
        ],
        temperature=0.0,
        max_tokens=5,   # We only need "yes" or "no"
    )
    answer = response.choices[0].message.content.strip().lower()
    return answer.startswith("yes")


def document_grading_node(state: RAGState) -> dict:
    """
    LangGraph node function.  Grades each retrieved chunk for relevance.
    Returns {"graded_docs": [...], "all_irrelevant": bool}.
    """
    query = state["rewritten_query"]
    retrieved = state["retrieved_docs"]
    logger.debug(f"[document_grading] entry | {len(retrieved)} chunks to grade")

    graded_docs = []
    for chunk in retrieved:
        relevant = _grade_chunk(query, chunk["content"])
        status = "RELEVANT" if relevant else "irrelevant"
        logger.debug(
            f"[document_grading] {status} | source={chunk['source']} "
            f"chunk_index={chunk['chunk_index']}"
        )
        if relevant:
            graded_docs.append(chunk)

    all_irrelevant = len(graded_docs) == 0
    logger.debug(
        f"[document_grading] exit | {len(graded_docs)} relevant, "
        f"all_irrelevant={all_irrelevant}"
    )

    return {
        "graded_docs": graded_docs,
        "all_irrelevant": all_irrelevant,
    }
