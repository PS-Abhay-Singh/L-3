"""One good piece of evidence is enough to proceed; the gaps become warnings, not blockers."""

from __future__ import annotations

from rca_agent.agent.evidence import EvidenceChecker
from rca_agent.config import Settings
from rca_agent.models import (
    EvidenceCheckRequest,
    EvidenceItem,
    EvidenceNeeded,
    Ticket,
    TicketBrief,
)

GOOD = (
    "2026-12-01T10:15:30Z INFO checkout started req-123\n"
    "2026-12-01T10:15:31Z ERROR payment gateway timeout req-123"
)
NAMES = ["Deploy notes", "Config dump", "Release history", "Owner list"]
TICKET = Ticket(key="PAY-1", title="Boom")


def request(evidence: list[EvidenceItem]) -> EvidenceCheckRequest:
    brief = TicketBrief(
        problem="p",
        expected_solution="e",
        known_facts=[],
        unknowns=[],
        evidence_needed=[EvidenceNeeded(item=n, why="w", steps=["1"]) for n in NAMES],
    )
    return EvidenceCheckRequest(brief=brief, evidence=evidence)


async def test_one_ok_item_is_enough_and_gaps_become_warnings(dev_settings: Settings) -> None:
    result = await EvidenceChecker(dev_settings).check(
        TICKET,
        request(
            [
                EvidenceItem(checklist_item="Deploy notes", content=GOOD),
                EvidenceItem(checklist_item="Config dump", content="too short"),
                EvidenceItem(
                    checklist_item="Release history", skipped=True, skip_reason="no access"
                ),
            ]
        ),
    )
    statuses = {v.checklist_item: v.status for v in result.items}
    assert statuses == {
        "Deploy notes": "ok",
        "Config dump": "needs_more",
        "Release history": "skipped",
        "Owner list": "missing",
    }
    assert result.ready_for_rca is True
    text = " ".join(result.proceed_warnings)
    assert "Owner list" in text and "not provided" in text.lower()
    assert "Config dump" in text and "Release history" in text
    assert "lower" in text.lower()  # the confidence note


async def test_nothing_usable_still_blocks(dev_settings: Settings) -> None:
    result = await EvidenceChecker(dev_settings).check(
        TICKET, request([EvidenceItem(checklist_item="Config dump", content="too short")])
    )
    assert result.ready_for_rca is False
    assert result.proceed_warnings == []  # nothing to proceed with, so no "proceed with" notes


async def test_everything_ok_has_no_warnings(dev_settings: Settings) -> None:
    evidence = [EvidenceItem(checklist_item=n, content=GOOD) for n in NAMES]
    result = await EvidenceChecker(dev_settings).check(TICKET, request(evidence))
    assert result.ready_for_rca is True and result.proceed_warnings == []
