from __future__ import annotations

import pytest
from pydantic import ValidationError

from rca_agent.config import Settings
from rca_agent.models import (
    EvidenceCheckRequest,
    EvidenceItem,
    EvidenceNeeded,
    TicketBrief,
)


def make_brief() -> TicketBrief:
    return TicketBrief(
        problem="p",
        expected_solution="e",
        known_facts=[],
        unknowns=[],
        evidence_needed=[
            EvidenceNeeded(item="Logs", why="w", steps=["1"]),
            EvidenceNeeded(item="Trace", why="w", steps=["1"]),
        ],
    )


def make_request(evidence: list[EvidenceItem], **kw: object) -> EvidenceCheckRequest:
    return EvidenceCheckRequest(brief=make_brief(), evidence=evidence, **kw)  # type: ignore[arg-type]


def test_request_rejects_unknown_checklist_item() -> None:
    with pytest.raises(ValidationError):
        make_request([EvidenceItem(checklist_item="Nope", content="x")])


def test_request_rejects_duplicate_items() -> None:
    with pytest.raises(ValidationError):
        make_request(
            [
                EvidenceItem(checklist_item="Logs", content="a"),
                EvidenceItem(checklist_item="Logs", content="b"),
            ]
        )


def test_request_rejects_window_start_after_end() -> None:
    with pytest.raises(ValidationError):
        make_request([], window_start="2026-12-02T00:00:00Z", window_end="2026-12-01T00:00:00Z")


def test_request_accepts_one_sided_window() -> None:
    req = make_request([], window_start="2026-12-01T00:00:00Z")
    assert req.window_end is None


def test_request_rejects_content_over_limit() -> None:
    with pytest.raises(ValidationError):
        EvidenceItem(checklist_item="Logs", content="x" * 1_000_001)
    assert EvidenceItem(checklist_item="Logs", content="x" * 1_000_000)


def test_request_rejects_more_than_ten_items() -> None:
    items = [EvidenceItem(checklist_item="Logs", content="x")] * 11
    with pytest.raises(ValidationError):
        make_request(items)


def test_evidence_cap_defaults() -> None:
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.max_evidence_chars == 8000
    assert s.max_evidence_total_chars == 24000
