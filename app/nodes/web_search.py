"""
app/nodes/web_search.py

Node 7: Web Search Fallback
────────────────────────────
Reads  : state["rewritten_query"]
Writes : state["web_search_results"], state["web_search_used"]

Uses Tavily Search API. Returns up to 4 results with title, url, snippet.
If Tavily returns nothing, sets web_search_results=[] so web_search_router
falls back to the fallback node.
"""

import logging
import os

from tavily import TavilyClient

from app.state import RAGState

logger = logging.getLogger(__name__)

WEB_SEARCH_MAX_RESULTS = 4


def web_search_node(state: RAGState) -> dict:
    query = state["rewritten_query"]
    logger.debug(f"[web_search] entry | query='{query}'")

    results = []
    try:
        client = TavilyClient(api_key=os.environ["TAVILY_API_KEY"])
        response = client.search(query, max_results=WEB_SEARCH_MAX_RESULTS)
        for r in response.get("results", []):
            results.append({
                "title":   r.get("title", ""),
                "url":     r.get("url", ""),
                "snippet": r.get("content", ""),
            })
    except Exception as e:
        logger.warning(f"[web_search] Tavily search failed: {e}")
        results = []

    logger.debug(f"[web_search] exit | {len(results)} results found")
    return {
        "web_search_results": results,
        "web_search_used": True,
    }
