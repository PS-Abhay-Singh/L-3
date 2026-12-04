"""Errors for the LLM layer.

`ProviderError` is INTERNAL: one provider failed, try the next one. Everything that inherits
`AnalysisError` is what callers (and the API, as HTTP 503) see.
"""

from __future__ import annotations


class AnalysisError(Exception):
    """The AI step could not produce an answer."""


class ModelRefusal(AnalysisError):
    """The model refused. This is an answer, not a failure, so it never triggers the fallback."""


class AllProvidersFailed(AnalysisError):
    """Every configured provider failed."""


class ProviderError(Exception):
    """One provider failed in a way that should trigger the fallback."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason
