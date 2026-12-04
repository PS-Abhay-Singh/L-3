from __future__ import annotations

import pytest

from rca_agent.agent.redaction import redact


def test_masks_aws_access_key() -> None:
    out, n = redact("key AKIAIOSFODNN7EXAMPLE used")
    assert "AKIAIOSFODNN7EXAMPLE" not in out
    assert "[REDACTED]" in out and n == 1


def test_masks_bearer_token() -> None:
    out, n = redact("Authorization: Bearer abc.def.ghi-123")
    assert "abc.def.ghi-123" not in out
    assert "[REDACTED]" in out and n == 1


def test_masks_jwt() -> None:
    jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiIxMjM0NTYifQ.SflKxwRJSMeKKF2QT4fwpMeJf36POk6yJV_adQssw5c"
    out, n = redact(f"token was {jwt} in the log")
    assert jwt not in out and n >= 1


def test_masks_key_value_secrets() -> None:
    text = 'password=hunter2 "api_key": "sk-123" token: abc123 secret=xyz'
    out, n = redact(text)
    for secret in ("hunter2", "sk-123", "abc123", "xyz"):
        assert secret not in out
    assert "password" in out and "api_key" in out  # keys stay, values go
    assert n == 4


def test_masks_emails() -> None:
    out, n = redact("user ann@example.com failed")
    assert "ann@example.com" not in out and n == 1


def test_plain_text_unchanged() -> None:
    line = "2026-12-01 10:15:32 ERROR checkout failed for order 42"
    assert redact(line) == (line, 0)


def test_redaction_is_idempotent() -> None:
    once, _ = redact("password=hunter2 ann@example.com")
    twice, n = redact(once)
    assert twice == once and n == 0


SECRET_SHAPES = [
    ("aws_secret_access_key=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY", "wJalrXUtnFEMI/K7MDENG"),
    ("client_secret=abc123def", "abc123def"),
    ("access_token=ya29.a0AfH6SMBx", "ya29.a0AfH6SMBx"),
    ("db_password=hunter2", "hunter2"),
    ('"refresh_token": "1//0abcDEF"', "1//0abcDEF"),
    ("SECRET_KEY = 'django-insecure-xyz'", "django-insecure-xyz"),
    ("secretKey=abc12345", "abc12345"),
    ("OPENAI_API_KEY=sk-proj-AbCdEf1234567890xyz", "sk-proj-AbCdEf1234567890xyz"),
    ("Authorization: Basic dXNlcjpwYXNzd29yZA==", "dXNlcjpwYXNzd29yZA=="),
    ("found sk-AbCdEfGhIjKlMnOpQrStUv in env", "sk-AbCdEfGhIjKlMnOpQrStUv"),
    ("pushed with ghp_" + "a" * 36, "a" * 36),
    ("slack xoxb-123456789012-abcdefABCDEF", "abcdefABCDEF"),
    (
        "-----BEGIN RSA PRIVATE KEY-----\nMIIEowIBAAKCAQEA\n-----END RSA PRIVATE KEY-----",
        "MIIEowIBAAKCAQEA",
    ),
]


@pytest.mark.parametrize(("text", "secret"), SECRET_SHAPES)
def test_masks_common_secret_shapes(text: str, secret: str) -> None:
    out, n = redact(text)
    assert secret not in out and n >= 1


def test_quoted_value_with_spaces_is_fully_masked() -> None:
    out, _ = redact('password="correct horse battery"')
    assert "horse" not in out and "battery" not in out


def test_json_object_value_is_not_corrupted() -> None:
    text = '{"token": {"id": 5}}'
    assert redact(text) == (text, 0)


def test_basic_in_prose_is_untouched() -> None:
    text = "Basic authentication failed for the checkout service"
    assert redact(text) == (text, 0)
