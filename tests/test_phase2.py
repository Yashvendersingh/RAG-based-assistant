"""
tests/test_phase2.py

Isolated tests for each Phase 2 node.
Run: python -m tests.test_phase2

Tests:
  1. State schema — all required fields present
  2. query_analysis_node — first call (retry_count stays 0)
  3. query_analysis_node — retry call (retry_count increments to 1)
  4. retrieval_node — returns TOP_K chunks with required keys
  5. document_grading_node — relevant query grades at least one chunk
  6. document_grading_node — nonsense query sets all_irrelevant=True
  7. generation_node — produces a non-empty answer with sources
  8. fallback_node — returns fixed string, no sources, no LLM call
"""

import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from app.state import RAGState
from app.nodes.query_analysis import query_analysis_node
from app.nodes.retrieval import retrieval_node
from app.nodes.document_grading import document_grading_node
from app.nodes.generation import generation_node
from app.nodes.fallback import fallback_node

PASS = "PASS"
FAIL = "FAIL"


def make_base_state(**overrides) -> RAGState:
    """Build a minimal valid state dict for testing."""
    base = RAGState(
        original_question="How do I declare path parameters in FastAPI?",
        session_id=None,
        rewritten_query="",
        query_type="",
        retrieved_docs=[],
        graded_docs=[],
        all_irrelevant=False,
        retry_count=0,
        final_answer="",
        sources_used=[],
    )
    base.update(overrides)
    return base


def test_state_schema():
    state = make_base_state()
    required = [
        "original_question", "session_id", "rewritten_query", "query_type",
        "retrieved_docs", "graded_docs", "all_irrelevant", "retry_count",
        "final_answer", "sources_used",
    ]
    missing = [k for k in required if k not in state]
    assert not missing, f"Missing keys: {missing}"
    print(f"  [{PASS}] state schema — all {len(required)} fields present")


def test_query_analysis_first_call():
    state = make_base_state()
    result = query_analysis_node(state)
    assert result["retry_count"] == 0, f"Expected 0, got {result['retry_count']}"
    assert result["rewritten_query"], "rewritten_query should not be empty"
    assert result["query_type"] in {"conceptual", "how-to", "troubleshooting", "api-reference"}, \
        f"Unexpected query_type: {result['query_type']}"
    print(f"  [{PASS}] query_analysis first call | rewritten='{result['rewritten_query']}' type={result['query_type']}")


def test_query_analysis_retry_call():
    """Re-entry: retry_count must increment from 0 to 1."""
    state = make_base_state(
        rewritten_query="path parameter declaration FastAPI",
        retry_count=0,
    )
    result = query_analysis_node(state)
    assert result["retry_count"] == 1, f"Expected 1, got {result['retry_count']}"
    print(f"  [{PASS}] query_analysis retry call | retry_count={result['retry_count']} rewritten='{result['rewritten_query']}'")


def test_retrieval_returns_chunks():
    state = make_base_state(
        rewritten_query="How to declare path parameters in FastAPI route functions",
    )
    result = retrieval_node(state)
    docs = result["retrieved_docs"]
    assert len(docs) > 0, "Expected at least 1 chunk"
    for key in ("content", "source", "chunk_index", "score"):
        assert key in docs[0], f"Missing key '{key}' in retrieved doc"
    print(f"  [{PASS}] retrieval | {len(docs)} chunks returned, sources={[d['source'] for d in docs]}")


def test_document_grading_relevant():
    state = make_base_state(
        rewritten_query="How to declare path parameters in FastAPI route functions",
    )
    retrieval_result = retrieval_node(state)
    state.update(retrieval_result)
    grading_result = document_grading_node(state)
    assert not grading_result["all_irrelevant"], \
        "Expected at least one relevant chunk for a clearly on-topic query"
    print(f"  [{PASS}] document_grading relevant | {len(grading_result['graded_docs'])} relevant chunks")


def test_document_grading_irrelevant():
    state = make_base_state(
        rewritten_query="quantum entanglement in superconducting materials",
        retrieved_docs=[
            {
                "content": "FastAPI is a modern, fast web framework for building APIs with Python.",
                "source": "first_steps.md",
                "chunk_index": 0,
                "score": 0.95,
            }
        ],
    )
    result = document_grading_node(state)
    assert result["all_irrelevant"] is True, "Expected all_irrelevant=True for off-topic query"
    print(f"  [{PASS}] document_grading irrelevant | all_irrelevant={result['all_irrelevant']}")


def test_generation_produces_answer():
    state = make_base_state(
        rewritten_query="How to declare path parameters in FastAPI",
        query_type="how-to",
        graded_docs=[
            {
                "content": (
                    "You can declare path parameters with the same syntax used by Python "
                    "format strings:\n\n```python\n@app.get('/items/{item_id}')\n"
                    "def read_item(item_id: int):\n    return {'item_id': item_id}\n```"
                ),
                "source": "path_params.md",
                "chunk_index": 2,
                "score": 0.12,
            }
        ],
    )
    result = generation_node(state)
    assert result["final_answer"], "final_answer should not be empty"
    assert "path_params.md" in result["sources_used"]
    print(f"  [{PASS}] generation | answer length={len(result['final_answer'])} sources={result['sources_used']}")


def test_fallback_no_llm():
    state = make_base_state(retry_count=2)
    result = fallback_node(state)
    assert "don't have enough information" in result["final_answer"]
    assert result["sources_used"] == []
    print(f"  [{PASS}] fallback | answer='{result['final_answer'][:60]}...'")


if __name__ == "__main__":
    print("\n=== Phase 2 Node Tests ===\n")
    tests = [
        test_state_schema,
        test_query_analysis_first_call,
        test_query_analysis_retry_call,
        test_retrieval_returns_chunks,
        test_document_grading_relevant,
        test_document_grading_irrelevant,
        test_generation_produces_answer,
        test_fallback_no_llm,
    ]
    passed = 0
    for test in tests:
        try:
            test()
            passed += 1
        except Exception as e:
            print(f"  [{FAIL}] {test.__name__} -- {e}")

    print(f"\n{passed}/{len(tests)} tests passed")
