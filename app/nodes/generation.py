"""
app/nodes/generation.py

Node 4: Generation
──────────────────
Reads  : state["graded_docs"], state["web_search_results"], state["web_search_used"],
         state["rewritten_query"], state["query_type"]
Writes : state["final_answer"], state["sources_used"]

What it does:
  Builds a context string from either:
    - graded_docs  (vector store path — normal flow)
    - web_search_results (web search path — triggered after retry exhaustion)

  Then calls the Groq LLM to produce a grounded, cited answer.
  sources_used is derived from metadata, never parsed from LLM output.
"""

import logging

from groq import Groq

from app.config import GROQ_API_KEY, GROQ_MODEL
from app.state import RAGState

logger = logging.getLogger(__name__)

_groq = Groq(api_key=GROQ_API_KEY)

_SYSTEM_PROMPT = """You are a technical documentation assistant. Answer the user's question
using ONLY the context provided below. Do not use any outside knowledge.

Rules:
- After each piece of information you use, add an inline citation: [source: filename or URL]
- If the context does not contain enough information to answer, say exactly:
  "The provided documentation does not contain enough information to answer this question."
- Be concise and precise. Prefer bullet points for multi-step answers.
- Do not repeat the question back to the user."""


def generation_node(state: RAGState) -> dict:
    """
    LangGraph node function. Generates a cited answer from either
    graded vector-store chunks or web search results.
    Returns {"final_answer": str, "sources_used": [str]}.
    """
    query = state["rewritten_query"]
    query_type = state.get("query_type", "conceptual")
    web_search_used = state.get("web_search_used", False)

    if web_search_used:
        # ── Web search path ───────────────────────────────────────────────────
        web_results = state.get("web_search_results", [])
        logger.debug(f"[generation] web path | {len(web_results)} web results")

        context_parts = []
        for i, r in enumerate(web_results, 1):
            context_parts.append(
                f"[Result {i} | source: {r['url']}]\n"
                f"Title: {r['title']}\n{r['snippet']}"
            )
        context = "\n\n---\n\n".join(context_parts)
        sources_used = [r["url"] for r in web_results if r.get("url")]
    else:
        # ── Vector store path ─────────────────────────────────────────────────
        chunks = state["graded_docs"]
        logger.debug(f"[generation] vector path | {len(chunks)} chunks")

        context_parts = []
        for i, chunk in enumerate(chunks, 1):
            context_parts.append(
                f"[Chunk {i} | source: {chunk['source']}]\n{chunk['content']}"
            )
        context = "\n\n---\n\n".join(context_parts)
        sources_used = sorted({chunk["source"] for chunk in chunks})

    user_message = (
        f"Query type: {query_type}\n"
        f"Question: {query}\n\n"
        f"Context:\n{context}"
    )

    response = _groq.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.2,
        max_tokens=1024,
    )

    final_answer = response.choices[0].message.content.strip()
    logger.debug(f"[generation] exit | sources={sources_used}")

    return {
        "final_answer": final_answer,
        "sources_used": sources_used,
    }
