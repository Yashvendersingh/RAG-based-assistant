"""
app/nodes/fallback.py

Node 5: Fallback
────────────────
Reads  : nothing (no state fields needed)
Writes : state["final_answer"], state["sources_used"]

What it does:
  Triggered when retry_count >= RETRY_LIMIT and all retrieved chunks are
  still irrelevant.  Returns a fixed "I don't know" response.

  Deliberately makes NO LLM call — there's no point asking the model to
  answer when retrieval has already confirmed the corpus doesn't cover
  the question.  This also keeps the fallback fast and free.
"""

import logging

from app.state import RAGState

logger = logging.getLogger(__name__)

_FALLBACK_ANSWER = (
    "I don't have enough information in the provided documentation "
    "to answer this question."
)


def fallback_node(state: RAGState) -> dict:
    """
    LangGraph node function.  Returns a fixed response with no LLM call.
    """
    logger.debug(
        f"[fallback] triggered | retry_count={state['retry_count']} "
        f"original_question='{state['original_question']}'"
    )
    return {
        "final_answer": _FALLBACK_ANSWER,
        "sources_used": [],
    }
