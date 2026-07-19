"""
app/graph.py

Assembles the full LangGraph StateGraph and compiles it into a runnable.

Graph structure:
    START
      └─► query_analysis
            └─► retrieval
                  └─► document_grading
                        └─► [grade_router]              ← conditional edge 1
                                  ├─ "generate"  ──► generation
                                  │                      └─► hallucination_check
                                  │                              └─► [hallucination_router]  ← conditional edge 3
                                  │                                        ├─ "pass" ──► END
                                  │                                        └─ "fail" ──► fallback ──► END
                                  ├─ "retry"     ──► query_analysis  (loop)
                                  └─ "web_search"──► web_search
                                                        └─► [web_search_router]  ← conditional edge 2
                                                                  ├─ "generate" ──► generation (web context)
                                                                  │                    └─► hallucination_check ──► ...
                                                                  └─ "fallback" ──► fallback ──► END

Three conditional edges:
  1. grade_router          — after grading: generate / retry / web_search
  2. web_search_router     — after web search: generate (with web results) / fallback (no results)
  3. hallucination_router  — after hallucination check: pass (END) / fail (fallback)
"""

import logging

from langgraph.graph import END, START, StateGraph

from app.config import RETRY_LIMIT
from app.nodes.document_grading import document_grading_node
from app.nodes.fallback import fallback_node
from app.nodes.generation import generation_node
from app.nodes.hallucination_check import hallucination_check_node
from app.nodes.query_analysis import query_analysis_node
from app.nodes.retrieval import retrieval_node
from app.nodes.web_search import web_search_node
from app.state import RAGState

logger = logging.getLogger(__name__)


# ── Conditional edge 1: Grading outcome router ────────────────────────────────

def grade_router(state: RAGState) -> str:
    """
    After document_grading:
      "generate"    — relevant chunks found, go to generation
      "retry"       — no relevant chunks, retries remain, rewrite and retry
      "web_search"  — no relevant chunks, retry limit hit, try web search
    """
    if not state["all_irrelevant"]:
        logger.debug(f"[grade_router] → generate | {len(state['graded_docs'])} graded docs")
        return "generate"

    if state["retry_count"] < RETRY_LIMIT:
        logger.debug(f"[grade_router] → retry | count={state['retry_count']} limit={RETRY_LIMIT}")
        return "retry"

    # Retry limit exhausted — try web search before giving up
    logger.debug(f"[grade_router] → web_search | count={state['retry_count']} limit={RETRY_LIMIT}")
    return "web_search"


# ── Conditional edge 2: Web search router ─────────────────────────────────────

def web_search_router(state: RAGState) -> str:
    """
    After web_search_node:
      "generate"  — web results found, generate answer from web context
      "fallback"  — web search returned nothing, give up
    """
    if state.get("web_search_results"):
        logger.debug(f"[web_search_router] → generate | {len(state['web_search_results'])} web results")
        return "generate"
    logger.debug("[web_search_router] → fallback | no web results")
    return "fallback"


# ── Conditional edge 3: Hallucination router ──────────────────────────────────

def hallucination_router(state: RAGState) -> str:
    """
    After hallucination_check:
      "pass" — answer is grounded, end the graph
      "fail" — hallucination detected, discard and return fallback
    """
    if state["hallucination_flag"]:
        logger.debug("[hallucination_router] → fail | hallucination detected")
        return "fail"
    logger.debug("[hallucination_router] → pass | answer grounded")
    return "pass"


# ── Graph assembly ────────────────────────────────────────────────────────────

def build_graph():
    """
    Constructs and compiles the RAG StateGraph.
    7 nodes, 3 conditional edges.
    Called once at startup; stored on FastAPI app.state.
    """
    graph = StateGraph(RAGState)

    # Register all seven nodes
    graph.add_node("query_analysis",      query_analysis_node)
    graph.add_node("retrieval",           retrieval_node)
    graph.add_node("document_grading",    document_grading_node)
    graph.add_node("generation",          generation_node)
    graph.add_node("hallucination_check", hallucination_check_node)
    graph.add_node("web_search",          web_search_node)
    graph.add_node("fallback",            fallback_node)

    # Linear edges: START → query_analysis → retrieval → document_grading
    graph.add_edge(START, "query_analysis")
    graph.add_edge("query_analysis", "retrieval")
    graph.add_edge("retrieval", "document_grading")

    # Conditional edge 1: after grading
    graph.add_conditional_edges(
        "document_grading",
        grade_router,
        {
            "generate":   "generation",
            "retry":      "query_analysis",
            "web_search": "web_search",
        },
    )

    # Conditional edge 2: after web search
    graph.add_conditional_edges(
        "web_search",
        web_search_router,
        {
            "generate": "generation",
            "fallback": "fallback",
        },
    )

    # generation always feeds into hallucination check
    graph.add_edge("generation", "hallucination_check")

    # Conditional edge 3: after hallucination check
    graph.add_conditional_edges(
        "hallucination_check",
        hallucination_router,
        {
            "pass": END,
            "fail": "fallback",
        },
    )

    # fallback always ends the graph
    graph.add_edge("fallback", END)

    compiled = graph.compile()
    logger.info("LangGraph RAG graph compiled (7 nodes, 3 conditional edges)")
    return compiled


# Module-level compiled graph — imported by FastAPI and test scripts
rag_graph = build_graph()
