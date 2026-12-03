"""Small text helpers."""

from __future__ import annotations


def trim_middle(text: str, max_chars: int) -> str:
    """Keep the head and tail of long text; drop the middle with a visible marker."""
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    marker = "\n[... trimmed ...]\n"
    keep = max(max_chars - len(marker), 0)
    head = keep * 2 // 3
    tail = keep - head
    return text[:head] + marker + (text[-tail:] if tail else "")
