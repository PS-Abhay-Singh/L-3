"""The formatter: renders the final answer text from the retrieved chunks."""

from __future__ import annotations


def format_answer(chunks: list[dict]) -> str:
    return "\n".join(c["text"] for c in chunks)
