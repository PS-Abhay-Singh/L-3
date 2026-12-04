"""Check that text a model quotes really appears in the text it was given."""

from __future__ import annotations


def squash(text: str) -> str:
    """Lowercase with whitespace collapsed, so quotes match despite spacing and case."""
    return " ".join(text.lower().split())


def quoted_in(quote: str, text: str, *, min_len: int = 6) -> bool:
    """True if `quote` (at least `min_len` characters once squashed) appears in `text`."""
    wanted = squash(quote)
    return len(wanted) >= min_len and wanted in squash(text)
