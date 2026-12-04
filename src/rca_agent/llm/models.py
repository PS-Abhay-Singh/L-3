"""Describes which provider answered and whether a fallback happened.

Standalone on purpose: `rca_agent.models` imports this, so it must not import back.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Generic, TypeVar

from pydantic import BaseModel

T = TypeVar("T")


class Attempt(BaseModel):
    provider: str
    ok: bool
    error: str | None = None  # a short reason such as "rate limit", never raw exception text


class LLMInfo(BaseModel):
    provider: str  # who produced the answer: "openai", "nvidia" or "canned"
    fallback_used: bool
    fallback_reason: str | None  # e.g. "openai failed (rate limit)"
    attempts: list[Attempt]


@dataclass
class LLMResult(Generic[T]):  # noqa: UP046 - keeps Python 3.11 compatibility
    parsed: T
    info: LLMInfo
