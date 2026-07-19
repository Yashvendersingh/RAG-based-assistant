"""
app/nodes/query_analysis.py

Node 1: Query Analysis
─────────────────────
Reads  : state["original_question"], state["retry_count"], state["rewritten_query"]
Writes : state["rewritten_query"], state["query_type"], state["retry_count"]

What it does:
  1. Detects whether this is a first call or a retry (by checking if
     rewritten_query already exists in state).
  2. On retry, increments retry_count so the router can track exhaustion.
  3. Calls the Groq LLM to rewrite the question into a cleaner retrieval
     query and classify it into one of four types.
  4. Returns only the fields it owns — LangGraph merges these into state.
"""

import json
import logging

from groq import Groq

from app.config import GROQ_API_KEY, GROQ_MODEL
from app.state import RAGState

logger = logging.getLogger(__name__)

# Groq client — initialised once at module load, reused across calls
_groq = Groq(api_key=GROQ_API_KEY)

# System prompt: tells the LLM exactly what JSON shape to return
_SYSTEM_PROMPT = """You are a query analysis assistant for a technical documentation search system.

Given a user question, return a JSON object with exactly two keys:
- "rewritten_query": a clearer, more specific version of the question optimised
  for semantic search over FastAPI documentation. Expand abbreviations, resolve
  pronouns, and add relevant technical terms. Keep it concise (1-2 sentences).
- "query_type": classify the question as exactly one of:
  conceptual | how-to | troubleshooting | api-reference

Return ONLY the JSON object, no explanation, no markdown fences."""


def query_analysis_node(state: RAGState) -> dict:
    """
    LangGraph node function.  Must return a dict of state keys to update.

    Retry detection: if 'rewritten_query' is already set in state, this is
    a re-entry after a failed retrieval attempt.  We increment retry_count
    and ask the LLM to try a different angle on the query.
    """
    logger.debug(f"[query_analysis] entry | retry_count={state['retry_count']}")

    is_retry = bool(state.get("rewritten_query"))  # False on first call
    new_retry_count = state["retry_count"] + 1 if is_retry else 0

    # On retry, nudge the LLM to rephrase differently
    retry_hint = ""
    if is_retry:
        retry_hint = (
            f"\n\nNote: a previous search using the query "
            f'"{state["rewritten_query"]}" returned no relevant results. '
            "Please rephrase the query using different terminology or a broader scope."
        )

    user_message = f"Question: {state['original_question']}{retry_hint}"

    response = _groq.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.0,   # Deterministic output for query rewriting
        max_tokens=200,
    )

    raw = response.choices[0].message.content.strip()
    logger.debug(f"[query_analysis] LLM raw output: {raw}")

    # Parse JSON — fall back gracefully if the LLM adds extra text
    try:
        # Strip markdown fences if the model added them despite instructions
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        parsed = json.loads(raw)
        rewritten_query = parsed["rewritten_query"]
        query_type = parsed["query_type"]
    except (json.JSONDecodeError, KeyError):
        # Fallback: use original question, default type
        logger.warning("[query_analysis] JSON parse failed, using original question as fallback")
        rewritten_query = state["original_question"]
        query_type = "conceptual"

    logger.debug(
        f"[query_analysis] exit | rewritten='{rewritten_query}' "
        f"type='{query_type}' retry_count={new_retry_count}"
    )

    return {
        "rewritten_query": rewritten_query,
        "query_type": query_type,
        "retry_count": new_retry_count,
    }
