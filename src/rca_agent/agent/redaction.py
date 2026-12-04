"""Mask secrets in evidence before it is sent to the model."""

from __future__ import annotations

import re

MASK = "[REDACTED]"

_KEY_NAME = r"[\w-]*(?:password|passwd|pwd|secret|token|api[_-]?key|private[_-]?key)[\w-]*"

# Each entry: (pattern, replacement). Order matters: specific shapes first. Patterns skip text
# that is already masked so that redaction is idempotent.
_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (  # PEM private key blocks
        re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----"),
        MASK,
    ),
    (re.compile(r"\beyJ[\w-]+\.[\w-]+\.[\w-]+"), MASK),  # JWT
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), MASK),  # AWS access key id
    (re.compile(r"\bsk-[A-Za-z0-9_-]{16,}"), MASK),  # OpenAI-style keys
    (re.compile(r"\b[ps]k-lf-[A-Za-z0-9-]{8,}"), MASK),  # Langfuse keys
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"), MASK),  # GitHub tokens
    (re.compile(r"\bxox[abpr]-[A-Za-z0-9-]+"), MASK),  # Slack tokens
    (re.compile(r"(?i)(\bBearer\s+)[A-Za-z0-9+/=._~-]{8,}"), rf"\1{MASK}"),
    # Basic auth: only values that look like base64 (a digit, +, / or =), so prose is untouched.
    (re.compile(r"(\bBasic\s+)(?=[A-Za-z0-9+/]*[0-9+/=])[A-Za-z0-9+/=]{8,}"), rf"\1{MASK}"),
    (
        # key = value, where the key name contains password/secret/token/api key...
        # The value is a quoted string (spaces allowed) or a bare word, never a JSON object.
        re.compile(
            rf"(?i)(\b{_KEY_NAME}[\"']?\s*[:=]\s*)"
            r"(?![\"']?\[REDACTED\])(?![{\[])(\"[^\"]*\"|'[^']*'|[^\s,;}\"']+)"
        ),
        rf"\1{MASK}",
    ),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"), MASK),  # email
]


def redact(text: str) -> tuple[str, int]:
    """Return `text` with secrets masked, and how many masks were applied."""
    total = 0
    for pattern, replacement in _PATTERNS:
        text, count = pattern.subn(replacement, text)
        total += count
    return text, total
