from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from rca_agent.agent.prompts import TICKET_BRIEF_SYSTEM, format_ticket_for_prompt
from rca_agent.agent.ticket_analyzer import AnalysisError, TicketAnalyzer
from rca_agent.config import Settings
from rca_agent.models import Comment, Ticket, TicketBrief


def make_ticket(**kw: Any) -> Ticket:
    return Ticket(key="PAY-1", title="Boom", description="It broke", status="To Do", **kw)


def test_system_prompt_forbids_invention_and_requires_steps() -> None:
    assert "NEVER invent facts" in TICKET_BRIEF_SYSTEM
    assert "unknowns" in TICKET_BRIEF_SYSTEM
    assert "step-by-step" in TICKET_BRIEF_SYSTEM


def test_format_trims_long_fields_and_limits_comments(dev_settings: Settings) -> None:
    dev_settings.max_description_chars = 200
    dev_settings.max_comments = 2
    ticket = make_ticket(
        comments=[Comment(author=f"u{i}", created="t", body="x" * 50) for i in range(5)]
    )
    ticket.description = "D" * 5000
    out = format_ticket_for_prompt(ticket, dev_settings)
    assert "[... trimmed ...]" in out
    assert "u4" in out and "u3" in out and "u0" not in out
    assert "showing the latest 2" in out


class FakeCompletions:
    def __init__(self, message: Any) -> None:
        self._message = message
        self.calls: list[dict[str, Any]] = []

    async def parse(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        return SimpleNamespace(choices=[SimpleNamespace(message=self._message)])


def fake_client(message: Any) -> tuple[Any, FakeCompletions]:
    comps = FakeCompletions(message)
    return SimpleNamespace(chat=SimpleNamespace(completions=comps)), comps


BRIEF = TicketBrief(
    problem="p", expected_solution="e", known_facts=["f"], unknowns=["u"], evidence_needed=[]
)


async def test_analyzer_calls_model_with_structured_output(dev_settings: Settings) -> None:
    client, comps = fake_client(SimpleNamespace(refusal=None, parsed=BRIEF))
    analyzer = TicketAnalyzer(dev_settings, client=client)  # type: ignore[arg-type]
    result = await analyzer.brief(make_ticket())
    assert result == BRIEF
    call = comps.calls[0]
    assert call["response_format"] is TicketBrief
    assert call["model"] == dev_settings.openai_model
    assert call["messages"][0]["content"] == TICKET_BRIEF_SYSTEM
    assert "Title: Boom" in call["messages"][1]["content"]


async def test_analyzer_raises_on_refusal(dev_settings: Settings) -> None:
    client, _ = fake_client(SimpleNamespace(refusal="no", parsed=None))
    analyzer = TicketAnalyzer(dev_settings, client=client)  # type: ignore[arg-type]
    with pytest.raises(AnalysisError):
        await analyzer.brief(make_ticket())


async def test_dev_mode_without_key_uses_canned_brief(dev_settings: Settings) -> None:
    analyzer = TicketAnalyzer(dev_settings)
    ticket = make_ticket()
    ticket.key = "PAY-101"
    brief = await analyzer.brief(ticket)
    assert brief.evidence_needed and all(e.steps for e in brief.evidence_needed)


async def test_no_key_and_no_canned_brief_raises(dev_settings: Settings) -> None:
    with pytest.raises(AnalysisError):
        await TicketAnalyzer(dev_settings).brief(make_ticket())
