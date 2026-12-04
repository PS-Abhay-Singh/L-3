"""The term-check logic: phrase search, then variants, then the whole file joined together.

Plain code only. No AI model sees any report text.
"""

from __future__ import annotations

import re
from typing import Protocol

from rca_agent.agent.rca_markdown import neutralise
from rca_agent.term_check.client import HL_CLOSE, HL_OPEN, Chunk, RawHit
from rca_agent.term_check.models import (
    TermCheckRequest,
    TermCheckResponse,
    TermMatch,
    TermResult,
)

MAX_VARIANTS = 6
SNIPPET_CHARS = 200
SNIPPET_LIMIT = 260  # the snippet plus its bold markers
_CONTEXT = 80  # characters kept before a match in a snippet
_SPACES = re.compile(r"\s+")


class Searcher(Protocol):
    async def find_files(self, name: str) -> list[str]: ...
    async def phrase_search(
        self, file_name: str, phrases: list[str]
    ) -> tuple[int, list[RawHit]]: ...
    async def iter_chunks(self, file_name: str) -> tuple[list[Chunk], bool]: ...


# --- variants -----------------------------------------------------------------------------------


def _toggle_plural(text: str) -> str:
    if text.endswith("s") and not text.endswith("ss") and len(text) > 3:
        return text[:-1]
    return text + "s"


def _swap_separator(text: str) -> str:
    if "-" in text:
        return text.replace("-", " ")
    if " " in text:
        return text.replace(" ", "-")
    return text


def variants(term: str) -> list[str]:
    """Other spellings to try: hyphen or space, singular or plural, then upper/lower/title case.

    At most six, never the term itself, no repeats.
    """
    swapped = _swap_separator(term)
    candidates = [
        swapped,
        _toggle_plural(term),
        _toggle_plural(swapped),
        term.lower(),
        term.upper(),
        term.title(),
    ]
    out: list[str] = []
    for candidate in candidates:
        if candidate and candidate != term and candidate not in out:
            out.append(candidate)
    return out[:MAX_VARIANTS]


# --- snippets -----------------------------------------------------------------------------------


def clean_snippet(text: str) -> str:
    """Turn a highlighted fragment into safe, short Markdown: matched words in **bold**."""
    text = _SPACES.sub(" ", text).strip()
    if len(text) > SNIPPET_CHARS:
        start = text.find(HL_OPEN)
        begin = max(0, start - _CONTEXT) if start >= 0 else 0
        window = text[begin : begin + SNIPPET_CHARS]
        # Keep the markers balanced after cutting.
        opened, closed = window.count(HL_OPEN), window.count(HL_CLOSE)
        if closed > opened:
            window = HL_OPEN + window
        elif opened > closed:
            window += HL_CLOSE
        text = window
    return neutralise(text).replace(HL_OPEN, "**").replace(HL_CLOSE, "**")


# --- the joined file ----------------------------------------------------------------------------


class _Joined:
    """All chunks as one text with whitespace collapsed, remembering which chunk each character
    came from."""

    def __init__(self, chunks: list[Chunk]) -> None:
        display: list[str] = []
        self.owner: list[int] = []
        for chunk in chunks:
            for word in chunk.text.split():
                if display:
                    display.append(" ")
                    self.owner.append(chunk.number)
                display.extend(word)
                self.owner.extend([chunk.number] * len(word))
        self.display = "".join(display)
        self.lower = "".join(c.lower() if len(c.lower()) == 1 else c for c in display)

    def find(self, needles: list[str], max_snippets: int) -> tuple[int, list[TermMatch]]:
        parts = sorted({_SPACES.sub(" ", n).strip().lower() for n in needles if n.strip()})
        parts.sort(key=len, reverse=True)
        if not parts:
            return 0, []
        pattern = re.compile("(?<!\\w)(?:" + "|".join(re.escape(p) for p in parts) + ")(?!\\w)")
        touched: set[int] = set()
        matches: list[TermMatch] = []
        for found in pattern.finditer(self.lower):
            chunks = sorted(set(self.owner[found.start() : found.end()]))
            touched.update(chunks)
            if len(matches) < max_snippets:
                before = self.display[max(0, found.start() - _CONTEXT) : found.start()]
                after = self.display[found.end() : found.end() + _CONTEXT]
                marked = before + HL_OPEN + self.display[found.start() : found.end()] + HL_CLOSE
                matches.append(TermMatch(chunks=chunks, snippet=clean_snippet(marked + after)))
        return len(touched), matches


# --- the check ----------------------------------------------------------------------------------


def _from_hits(term: str, count: int, hits: list[RawHit], tried: list[str]) -> TermResult:
    return TermResult(
        term=term,
        found=True,
        match_count=count,
        matches=[
            TermMatch(
                chunks=[h.chunk] if h.chunk is not None else [], snippet=clean_snippet(h.snippet)
            )
            for h in hits
        ],
        variants_tried=tried,
        method="variant" if tried else "phrase",
    )


async def check_terms(
    searcher: Searcher, request: TermCheckRequest, *, max_snippets: int = 5
) -> TermCheckResponse:
    """Check each term in the file. 'File not in the index' and 'term not found' are separate."""
    files = await searcher.find_files(request.file_name)
    if not files:
        return TermCheckResponse(file_name=request.file_name, file_found=False)
    if len(files) > 1:
        return TermCheckResponse(
            file_name=request.file_name,
            file_found=True,
            ambiguous_files=files,
            warnings=[
                f"'{request.file_name}' matches {len(files)} files. "
                "Type the exact file name to search one of them."
            ],
        )
    file_name = files[0]
    results: dict[str, TermResult] = {}
    pending: list[tuple[str, list[str]]] = []
    for term in request.terms:
        count, hits = await searcher.phrase_search(file_name, [term])
        if count > 0:
            results[term] = _from_hits(term, count, hits, [])
            continue
        tried = variants(term)
        if tried:
            count, hits = await searcher.phrase_search(file_name, tried)
            if count > 0:
                results[term] = _from_hits(term, count, hits, tried)
                continue
        pending.append((term, tried))

    warnings: list[str] = []
    scanned: int | None = None
    if pending:
        chunks, cut = await searcher.iter_chunks(file_name)
        scanned = len(chunks)
        joined = _Joined(chunks)
        for term, tried in pending:
            count, matches = joined.find([term, *tried], max_snippets)
            results[term] = TermResult(
                term=term,
                found=count > 0,
                match_count=count,
                matches=matches,
                variants_tried=tried,
                method="joined" if count > 0 else "none",
                cut_off=cut and count == 0,
            )
        if cut and any(r.cut_off for r in results.values()):
            warnings.append(
                f"{file_name} has more chunks than the limit, so only the first {scanned} were "
                "read. A term that was not found may still be later in the file."
            )
    return TermCheckResponse(
        file_name=request.file_name,
        file_found=True,
        matched_file=file_name,
        terms=[results[t] for t in request.terms],
        chunks_scanned=scanned,
        warnings=warnings,
    )
