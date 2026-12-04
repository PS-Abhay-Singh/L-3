"""gate.company_resolution: decide which company the user means before any retrieval runs."""

from __future__ import annotations


def candidate_ids(matches: list[dict]) -> list[str]:
    # One id per matching company name.
    return [str(m["parent_id"]) for m in matches]


def resolve_company(matches: list[dict]) -> dict:
    """Return the gate outcome: a single company, or an interrupt asking the user to choose."""
    ids = candidate_ids(matches)
    if len(set(ids)) == 1:
        # Only one distinct id, so the question is treated as unambiguous.
        return {"outcome": "resolved", "company_id": ids[0]}
    return {"outcome": "interrupt", "candidates": [m["name"] for m in matches]}
