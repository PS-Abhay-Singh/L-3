"""retrieve_chunks: fetch document chunks for the resolved company."""

from __future__ import annotations


def retrieve_chunks(company_id: str, query: str, limit: int = 20) -> list[dict]:
    chunks = _search_index(company_id, query)
    return chunks[:limit]


def _search_index(company_id: str, query: str) -> list[dict]:
    return [{"company_id": company_id, "text": f"chunk about {query}"}]
