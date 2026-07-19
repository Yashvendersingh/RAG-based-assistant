"""
app/state.py

Defines the RAGState TypedDict — the single shared data structure that flows
through every node in the LangGraph graph.

Each field is annotated with which node writes it and which node reads it,
so you can trace data flow without opening each node file.
"""

from typing import Optional, TypedDict


class RAGState(TypedDict):
    # ── Input ────────────────────────────────────────────────────────────────
    # Set once by the API layer before graph.invoke(); never mutated after that.
    original_question: str       # Raw user question as typed.
    session_id: Optional[str]    # Caller-supplied ID (reserved for future memory).

    # ── Query Analysis outputs ────────────────────────────────────────────────
    # Written by: query_analysis_node   Read by: retrieval_node, generation_node
    rewritten_query: str         # Expanded/clarified query optimised for retrieval.
    query_type: str              # conceptual | how-to | troubleshooting | api-reference

    # ── Retrieval outputs ─────────────────────────────────────────────────────
    # Written by: retrieval_node   Read by: document_grading_node
    retrieved_docs: list[dict]   # Top-k chunks: {content, source, chunk_index, score}

    # ── Grading outputs ───────────────────────────────────────────────────────
    # Written by: document_grading_node   Read by: grade_router, generation_node
    graded_docs: list[dict]      # Subset of retrieved_docs that passed relevance grading.
    all_irrelevant: bool         # True when graded_docs is empty — triggers retry/fallback.

    # ── Retry control ─────────────────────────────────────────────────────────
    # Written by: query_analysis_node (incremented on re-entry)
    # Read by: grade_router (checked against RETRY_LIMIT)
    retry_count: int             # Starts at 0; incremented each time query_analysis re-runs.

    # ── Web search fallback ───────────────────────────────────────────────────
    # Written by: web_search_node   Read by: web_search_router, generation_node
    web_search_results: list[dict]  # DuckDuckGo results: {title, url, snippet}
    web_search_used: bool           # True if web search was triggered this run.

    # ── Hallucination check outputs ───────────────────────────────────────────
    # Written by: hallucination_check_node   Read by: hallucination_router
    hallucination_flag: bool     # True if answer is NOT supported by context (hallucinated).

    # ── Final outputs ─────────────────────────────────────────────────────────
    # Written by: generation_node OR fallback_node
    final_answer: str            # The answer string returned to the user.
    sources_used: list[str]      # Source filenames cited in the answer.
