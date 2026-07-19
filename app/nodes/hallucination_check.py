"""
app/nodes/hallucination_check.py

Node 6: Hallucination Check
────────────────────────────
Reads  : state["final_answer"], state["graded_docs"]
Writes : state["hallucination_flag"]

What it does:
  After generation, asks the Groq LLM one yes/no question:
  "Is every claim in this answer directly supported by the provided context?"

  If the answer is "no" (hallucination detected), hallucination_flag is set
  to True and the hallucination_router sends the graph to the fallback node,
  replacing the hallucinated answer with the safe "I don't know" response.

  If the answer is "yes" (grounded), hallucination_flag is False and the
  graph ends normally with the generated answer.

  This reuses the exact same "LLM grades something" pattern as document_grading,
  making it the natural extension of the self-corrective RAG theme.
"""

import logging

from groq import Groq

from app.config import GROQ_API_KEY, GROQ_MODEL
from app.state import RAGState

logger = logging.getLogger(__name__)

_groq = Groq(api_key=GROQ_API_KEY)

_SYSTEM_PROMPT = """You are a hallucination detector for a RAG (Retrieval-Augmented Generation) system.

Given a generated answer and the context chunks it was based on, decide whether
the answer is broadly supported by the context. Minor paraphrasing and reasonable
inferences from the context are acceptable.

Reply with a single word: yes or no.
- yes = the answer is grounded in the context (no significant hallucinations)
- no  = the answer contains major claims clearly absent from the context

Be lenient: only reply 'no' if the answer invents facts not present anywhere in the context.
No explanation. No punctuation. Just: yes  or  no"""


def hallucination_check_node(state: RAGState) -> dict:
    """
    LangGraph node function. Checks if the generated answer is grounded.
    Returns {"hallucination_flag": bool}.
    True  = hallucination detected → hallucination_router sends to fallback.
    False = answer is grounded     → hallucination_router sends to END.
    """
    answer = state["final_answer"]
    chunks = state["graded_docs"]
    logger.debug(f"[hallucination_check] entry | answer_len={len(answer)}")

    # Build the context string from graded chunks (same chunks used for generation)
    context = "\n\n---\n\n".join(
        f"[source: {c['source']}]\n{c['content']}" for c in chunks
    )

    response = _groq.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {"role": "system", "content": _SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Context:\n{context}\n\n"
                    f"Generated answer:\n{answer}\n\n"
                    "Is every claim in the answer supported by the context?"
                ),
            },
        ],
        temperature=0.0,
        max_tokens=5,
    )

    verdict = response.choices[0].message.content.strip().lower()
    # "yes" → grounded (no hallucination), "no" → hallucinated
    hallucination_flag = not verdict.startswith("yes")

    logger.debug(
        f"[hallucination_check] exit | verdict='{verdict}' "
        f"hallucination_flag={hallucination_flag}"
    )
    return {"hallucination_flag": hallucination_flag}
