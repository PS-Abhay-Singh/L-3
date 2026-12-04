"""Pure helpers for the Term check page."""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from rca_agent.term_check.models import TermCheckRequest

TERM_CHECK_TIMEOUT_SECONDS = 60.0  # a long file is read in several pages


def parse_terms(text: str) -> list[str]:
    """One term per line (a comma belongs to the term, as in 'Smith, John'); blanks are dropped."""
    return [line.strip() for line in text.splitlines() if line.strip()]


def build_term_request(file_name: str, terms_text: str) -> dict[str, Any]:
    """The request body, checked with the same rules as the API so errors show before sending."""
    try:
        request = TermCheckRequest(file_name=file_name, terms=parse_terms(terms_text))
    except ValidationError as exc:
        message = str(exc.errors()[0]["msg"]).removeprefix("Value error, ")
        raise ValueError(message) from exc
    return {"file_name": request.file_name, "terms": request.terms}


def chunk_label(chunks: list[int]) -> str:
    if not chunks:
        return "Chunk ?"
    if len(chunks) == 1:
        return f"Chunk {chunks[0]}"
    return f"Chunks {chunks[0]}-{chunks[-1]}"


def result_label(result: dict[str, Any]) -> str:
    """One line saying what happened for a term."""
    if not result["found"]:
        if result.get("cut_off"):
            return "Not found in the part read (file cut off)"
        return "Not found"
    count = result["match_count"]
    base = f"Found in {count} chunk{'s' if count != 1 else ''}"
    method = result.get("method")
    if method == "variant":
        return f"{base}, as a variant spelling"
    if method == "joined":
        return f"{base}, across a chunk boundary (joined text)"
    return base
