from __future__ import annotations

from typing import Any

import pytest
from pydantic import SecretStr

from rca_agent.agent.evidence import EvidenceChecker
from rca_agent.agent.ticket_analyzer import TicketAnalyzer
from rca_agent.config import Settings
from rca_agent.llm import AnalysisError, ProviderChain, ProviderError
from rca_agent.models import (
    EvidenceCheckRequest,
    EvidenceItem,
    EvidenceNeeded,
    ItemReview,
    LLMEvidenceReview,
    Ticket,
    TicketBrief,
)

BRIEF = TicketBrief(
    problem="p", expected_solution="e", known_facts=[], unknowns=[], evidence_needed=[]
)
LOGS = "Gateway logs"
GOOD = (
    "2026-12-01T10:15:30Z INFO checkout started req-123\n"
    "2026-12-01T10:15:31Z ERROR payment gateway timeout req-123"
)
TICKET = Ticket(key="PAY-1", title="Boom")


class FakeProvider:
    def __init__(self, name: str, result: Any) -> None:
        self.name = name
        self._result = result
        self.calls = 0

    async def parse(self, messages: Any, schema: Any) -> Any:
        self.calls += 1
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


def failing_then(result: Any) -> ProviderChain:
    return ProviderChain(
        [FakeProvider("openai", ProviderError("rate limit")), FakeProvider("nvidia", result)]
    )


def evidence_request() -> EvidenceCheckRequest:
    brief = TicketBrief(
        problem="p",
        expected_solution="e",
        known_facts=[],
        unknowns=[],
        evidence_needed=[EvidenceNeeded(item=LOGS, why="w", steps=["1"])],
    )
    return EvidenceCheckRequest(
        brief=brief, evidence=[EvidenceItem(checklist_item=LOGS, content=GOOD)]
    )


async def test_brief_uses_fallback_when_openai_fails(dev_settings: Settings) -> None:
    analyzer = TicketAnalyzer(dev_settings, chain=failing_then(BRIEF))
    brief, info = await analyzer.brief_with_info(TICKET)
    assert brief == BRIEF
    assert info.provider == "nvidia" and info.fallback_used is True
    assert info.fallback_reason == "openai failed (rate limit)"
    assert (await analyzer.brief(TICKET)) == BRIEF  # brief() still returns a plain TicketBrief


def test_only_nvidia_key_works_alone(dev_settings: Settings) -> None:
    settings = dev_settings.model_copy(update={"nvidia_api_key": SecretStr("nv-test")})
    assert TicketAnalyzer(settings)._chain.names == ["nvidia"]
    assert EvidenceChecker(settings)._chain.names == ["nvidia"]


async def test_no_keys_in_dev_mode_returns_canned_info(dev_settings: Settings) -> None:
    ticket = Ticket(key="PAY-101", title="x")
    _, info = await TicketAnalyzer(dev_settings).brief_with_info(ticket)
    assert info.provider == "canned" and info.fallback_used is False and info.attempts == []


async def test_no_keys_outside_dev_mode_names_both_keys(dev_settings: Settings) -> None:
    settings = dev_settings.model_copy(update={"dev_mode": False})
    with pytest.raises(AnalysisError, match="OPENAI_API_KEY.*NVIDIA_API_KEY"):
        await TicketAnalyzer(settings).brief_with_info(Ticket(key="PAY-101", title="x"))
    with pytest.raises(AnalysisError, match="OPENAI_API_KEY.*NVIDIA_API_KEY"):
        await EvidenceChecker(settings).check(TICKET, evidence_request())


async def test_evidence_check_reports_fallback_in_llm_field(dev_settings: Settings) -> None:
    review = LLMEvidenceReview(
        items=[ItemReview(checklist_item=LOGS, status="ok", reason="fine", follow_ups=[])],
        overall_gaps=[],
    )
    checker = EvidenceChecker(dev_settings, chain=failing_then(review))
    result = await checker.check(TICKET, evidence_request())
    assert result.ai_reviewed is True
    assert result.llm is not None
    assert result.llm.provider == "nvidia" and result.llm.fallback_used is True


async def test_rules_only_run_has_no_llm_info(dev_settings: Settings) -> None:
    result = await EvidenceChecker(dev_settings).check(TICKET, evidence_request())
    assert result.ai_reviewed is False and result.llm is None


async def test_all_providers_failing_raises_analysis_error(dev_settings: Settings) -> None:
    def broken() -> ProviderChain:
        return ProviderChain(
            [
                FakeProvider("openai", ProviderError("rate limit")),
                FakeProvider("nvidia", ProviderError("timeout")),
            ]
        )

    with pytest.raises(AnalysisError, match="openai: rate limit; nvidia: timeout"):
        await TicketAnalyzer(dev_settings, chain=broken()).brief(TICKET)
    with pytest.raises(AnalysisError, match="openai: rate limit; nvidia: timeout"):
        await EvidenceChecker(dev_settings, chain=broken()).check(TICKET, evidence_request())
