"""
tests/test_phase3.py

End-to-end graph tests for Phase 3.
Run: python -m tests.test_phase3

Tests:
  1. Happy path       — relevant question → real answer, retry_count=0
  2. Full fallback    — nonsense question → exhausts retries, returns "I don't know"
  3. grade_router     — unit tests for all three routing outcomes
  4. Retry increment  — verify retry_count reaches exactly RETRY_LIMIT before fallback
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.graph import rag_graph, grade_router
from app.config import RETRY_LIMIT
from app.state import RAGState

PASS = "PASS"
FAIL = "FAIL"


def make_initial_state(question: str) -> dict:
    """
    Build the initial state dict the API layer passes to graph.invoke().
    retry_count starts at 0; all output fields start empty.
    """
    return {
        "original_question": question,
        "session_id": None,
        "rewritten_query": "",
        "query_type": "",
        "retrieved_docs": [],
        "graded_docs": [],
        "all_irrelevant": False,
        "retry_count": 0,
        "final_answer": "",
        "sources_used": [],
    }


# ── Test 1: Happy path ────────────────────────────────────────────────────────

def test_happy_path():
    """
    A question clearly covered by the corpus should:
    - Return a non-empty final_answer
    - Cite at least one source
    - Have retry_count == 0 (no retries needed)
    - Have all_irrelevant == False
    """
    state = make_initial_state("How do I declare path parameters in FastAPI?")
    result = rag_graph.invoke(state)

    assert result["final_answer"], "final_answer should not be empty"
    assert result["sources_used"], "sources_used should not be empty"
    assert result["retry_count"] == 0, \
        f"Expected retry_count=0, got {result['retry_count']}"
    assert result["all_irrelevant"] is False, "all_irrelevant should be False"

    print(f"  [{PASS}] happy path")
    print(f"          query_type   : {result['query_type']}")
    print(f"          retry_count  : {result['retry_count']}")
    print(f"          sources_used : {result['sources_used']}")
    print(f"          answer[:120] : {result['final_answer'][:120]}")


# ── Test 2: Full fallback (retry exhaustion) ──────────────────────────────────

def test_full_fallback():
    """
    A question completely outside the corpus should:
    - Exhaust all retries (retry_count == RETRY_LIMIT)
    - Return the fixed fallback string
    - Have empty sources_used
    """
    state = make_initial_state(
        "What is the boiling point of tungsten in Kelvin?"
    )
    result = rag_graph.invoke(state)

    assert "don't have enough information" in result["final_answer"], \
        f"Expected fallback answer, got: {result['final_answer']}"
    assert result["sources_used"] == [], \
        f"Expected empty sources, got: {result['sources_used']}"
    assert result["retry_count"] == RETRY_LIMIT, \
        f"Expected retry_count={RETRY_LIMIT}, got {result['retry_count']}"

    print(f"  [{PASS}] full fallback")
    print(f"          retry_count  : {result['retry_count']} (limit={RETRY_LIMIT})")
    print(f"          answer       : {result['final_answer']}")


# ── Test 3: grade_router unit tests ──────────────────────────────────────────

def test_grade_router_generate():
    """Router returns 'generate' when graded_docs is non-empty."""
    state = RAGState(
        original_question="test", session_id=None,
        rewritten_query="test", query_type="how-to",
        retrieved_docs=[], graded_docs=[{"content": "x", "source": "a.md",
                                         "chunk_index": 0, "score": 0.1}],
        all_irrelevant=False, retry_count=0,
        final_answer="", sources_used=[],
    )
    route = grade_router(state)
    assert route == "generate", f"Expected 'generate', got '{route}'"
    print(f"  [{PASS}] grade_router → generate (all_irrelevant=False)")


def test_grade_router_retry():
    """Router returns 'retry' when all_irrelevant=True and retries remain."""
    state = RAGState(
        original_question="test", session_id=None,
        rewritten_query="test", query_type="how-to",
        retrieved_docs=[], graded_docs=[],
        all_irrelevant=True, retry_count=0,   # 0 < RETRY_LIMIT=2 → retry
        final_answer="", sources_used=[],
    )
    route = grade_router(state)
    assert route == "retry", f"Expected 'retry', got '{route}'"
    print(f"  [{PASS}] grade_router → retry (all_irrelevant=True, retry_count=0 < {RETRY_LIMIT})")


def test_grade_router_fallback():
    """Router returns 'fallback' when all_irrelevant=True and limit reached."""
    state = RAGState(
        original_question="test", session_id=None,
        rewritten_query="test", query_type="how-to",
        retrieved_docs=[], graded_docs=[],
        all_irrelevant=True, retry_count=RETRY_LIMIT,  # == limit → fallback
        final_answer="", sources_used=[],
    )
    route = grade_router(state)
    assert route == "fallback", f"Expected 'fallback', got '{route}'"
    print(f"  [{PASS}] grade_router → fallback (all_irrelevant=True, retry_count={RETRY_LIMIT} >= {RETRY_LIMIT})")


# ── Test 4: Retry counter reaches exactly RETRY_LIMIT ────────────────────────

def test_retry_count_exact():
    """
    Verify the retry counter increments correctly:
    - Starts at 0
    - After full fallback path, equals exactly RETRY_LIMIT (not RETRY_LIMIT+1)
    This confirms query_analysis increments on re-entry and the router
    checks the value BEFORE the node runs again.
    """
    state = make_initial_state("What is the melting point of osmium?")
    result = rag_graph.invoke(state)

    assert result["retry_count"] == RETRY_LIMIT, \
        f"Expected retry_count=={RETRY_LIMIT}, got {result['retry_count']}"
    print(f"  [{PASS}] retry_count exact | final retry_count={result['retry_count']} == RETRY_LIMIT={RETRY_LIMIT}")


# ── Runner ────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n=== Phase 3 Graph Tests ===\n")
    tests = [
        test_grade_router_generate,
        test_grade_router_retry,
        test_grade_router_fallback,
        test_happy_path,
        test_full_fallback,
        test_retry_count_exact,
    ]
    passed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  [{FAIL}] {test.__name__} -- {e}")

    print(f"\n{passed}/{len(tests)} tests passed")
