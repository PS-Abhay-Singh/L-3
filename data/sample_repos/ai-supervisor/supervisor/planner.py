"""The execution planner: turns the request facts into the steps the agent runs."""

from __future__ import annotations


def plan(request: dict) -> list[str]:
    steps = ["prepare_input"]
    if request.get("rag_required"):
        steps.append("retrieve_chunks")
    steps.append("resolve_recency")
    return steps
