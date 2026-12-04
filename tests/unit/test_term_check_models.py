"""The term-check request rules and the new settings."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from rca_agent.config import Settings
from rca_agent.term_check.models import TermCheckRequest


def make(file_name: str = "70241.pdf", terms: list[str] | None = None) -> TermCheckRequest:
    return TermCheckRequest(file_name=file_name, terms=terms if terms is not None else ["notes"])


def test_a_valid_request_is_trimmed() -> None:
    request = make(" 70241.pdf ", ["  senior notes  "])
    assert request.file_name == "70241.pdf" and request.terms == ["senior notes"]


@pytest.mark.parametrize("name", ["", "   ", "a" * 201, "a/b.pdf", 'a".pdf', "a*.pdf", "a\n.pdf"])
def test_a_bad_file_name_is_rejected(name: str) -> None:
    with pytest.raises(ValidationError):
        make(name)


@pytest.mark.parametrize("name", ["70241.pdf", "70241", "Annual report 2024.pdf", "a-b_c.1.pdf"])
def test_ordinary_file_names_are_accepted(name: str) -> None:
    assert make(name).file_name == name


def test_terms_are_limited_in_number_and_length() -> None:
    with pytest.raises(ValidationError):
        make(terms=[])
    with pytest.raises(ValidationError):
        make(terms=["   "])
    with pytest.raises(ValidationError):
        make(terms=["x" * 201])
    with pytest.raises(ValidationError):
        make(terms=[f"term {i}" for i in range(21)])
    assert len(make(terms=[f"term {i}" for i in range(20)]).terms) == 20


def test_blank_terms_are_dropped_and_duplicates_removed_in_order() -> None:
    request = make(terms=["b", " ", "a", "b", "a "])
    assert request.terms == ["b", "a"]


def test_a_control_character_in_a_term_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make(terms=["bad\x00term"])
    with pytest.raises(ValidationError):
        make(terms=["line\nbreak"])


def test_quotes_and_wildcards_are_fine_in_a_term() -> None:
    odd = ['5" notes', "a\\b", "what*", "who?", "x:y", "a/b"]
    assert make(terms=odd).terms == odd


def test_the_new_settings_have_safe_defaults() -> None:
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.opensearch_url == "" and settings.opensearch_password is None
    assert settings.opensearch_index == "finance_reports_lucene_v3"
    assert settings.opensearch_verify_certs is True and settings.opensearch_ca_certs is None
    assert settings.opensearch_chunk_field == "chunk_index"
    assert settings.opensearch_timeout_seconds == 15
    assert settings.opensearch_max_snippets == 5 and settings.opensearch_max_chunks == 5000


@pytest.mark.parametrize("name", ["opensearch_max_snippets", "opensearch_max_chunks"])
def test_limits_below_one_are_rejected(name: str) -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, **{name: 0})  # type: ignore[call-arg]


def test_the_password_is_never_printed() -> None:
    settings = Settings(_env_file=None, opensearch_password="s3cret-pw")  # type: ignore[call-arg]
    assert "s3cret-pw" not in repr(settings) and "s3cret-pw" not in str(settings)
