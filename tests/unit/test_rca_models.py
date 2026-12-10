from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError

from rca_agent import models
from rca_agent.config import Settings
from rca_agent.models import (
    LLMRCA,
    CodeAction,
    ConfirmedCulprit,
    LLMCodeStep,
    RCAReport,
    RCARequest,
)

CULPRIT = ConfirmedCulprit(
    stage="company resolution",
    observation_ids=["aaaaaaaaaaaaaaa2"],
    why="ids repeat",
    confidence="medium",
    check_next=[],
    session_ids=[],
    engineer_notes=[],
)


def test_request_limits_and_consent_default() -> None:
    request = RCARequest(culprit=CULPRIT, digest="d")
    assert request.allow_code_to_ai is False and request.hints == ""
    with pytest.raises(ValidationError):
        RCARequest(culprit=CULPRIT, digest="d", hints="x" * 2001)
    with pytest.raises(ValidationError):
        RCARequest(culprit=CULPRIT, digest="x" * 100_001)


def _walk(node: Any) -> list[dict[str, Any]]:
    found = []
    if isinstance(node, dict):
        found.append(node)
        for value in node.values():
            found.extend(_walk(value))
    elif isinstance(node, list):
        for value in node:
            found.extend(_walk(value))
    return found


@pytest.mark.parametrize("schema", [LLMRCA, LLMCodeStep])
def test_llm_schemas_are_strict_output_safe(schema: type) -> None:
    raw = schema.model_json_schema()  # type: ignore[attr-defined]
    for node in _walk(raw):
        assert "default" not in node
        if "properties" in node:
            assert set(node["properties"]) == set(node.get("required", []))


def test_code_action_kinds() -> None:
    CodeAction(kind="read_file", repo="r", target="a.py", start_line=0, end_line=0, why="w")
    with pytest.raises(ValidationError):
        CodeAction(kind="delete", repo="r", target="a", start_line=0, end_line=0, why="w")  # type: ignore[arg-type]


def test_report_round_trips_through_json() -> None:
    report = RCAReport(
        summary="s",
        root_cause="r",
        confidence="low",
        hypotheses=[],
        suggested_fix="f",
        not_proven=[],
        next_checks=[],
        files_read=[],
        refs=["ai-supervisor@main@abc1234"],
        related_pull_requests=[],
        warnings=[],
        redactions=0,
        rounds=1,
        llm=[],
        markdown="# RCA",
    )
    assert RCAReport(**json.loads(report.model_dump_json())) == report


def test_old_stub_models_are_gone() -> None:
    assert not hasattr(models, "RCAResult") and not hasattr(models, "SuspectFile")


def test_code_limits_have_defaults() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.max_code_chars == 24000 and s.max_code_total_chars == 40000
    assert s.max_code_file_bytes == 200_000 and s.max_code_listing == 3000
    assert s.rca_max_rounds == 2 and s.bitbucket_timeout_seconds == 15
    assert s.sample_repos_dir.name == "sample_repos"


def test_request_branch_defaults_to_none_and_is_bounded() -> None:
    assert RCARequest(culprit=CULPRIT, digest="d").branch == ""
    assert RCARequest(culprit=CULPRIT, digest="d", branch="backup/prod/from-2026-11-18").branch
    with pytest.raises(ValidationError):
        RCARequest(culprit=CULPRIT, digest="d", branch="x" * 201)
