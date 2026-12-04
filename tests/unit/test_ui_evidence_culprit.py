"""Checklist mode: after the evidence check, find the culprit, confirm it, generate the RCA."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "src" / "rca_agent" / "ui" / "app.py"
SAMPLES = ROOT / "data" / "sample_tickets"
TICKET = json.loads((SAMPLES / "PAY-101.json").read_text(encoding="utf-8"))
BRIEF = json.loads((SAMPLES / "PAY-101.brief.json").read_text(encoding="utf-8"))

SUSPECT = {
    "stage": "company resolution",
    "observation_ids": [],
    "evidence": ["candidate_ids=[10417, 10417]"],
    "why": "one id repeated",
    "confidence": "medium",
    "check_next": ["Open the gate log"],
}
OPENAI = {
    "provider": "openai",
    "fallback_used": False,
    "fallback_reason": None,
    "attempts": [{"provider": "openai", "ok": True, "error": None}],
}
ANALYSIS = {
    "summary": "The gate looks wrong.",
    "suspects": [SUSPECT],
    "ready_for_phase3": True,
    "missing_info": ["What the planner received"],
    "traces": [],
    "warnings": ["Screenshots (1) are not used to find the culprit; only text is read."],
    "digest": "## Gateway logs\ncandidate_ids=[10417, 10417]",
    "redactions": 0,
    "llm": OPENAI,
}
CHAT = {
    "reply": "Agreed, the ids repeat.",
    "suspects": [{**SUSPECT, "confidence": "high"}],
    "ready_for_phase3": True,
    "questions": [],
    "warnings": [],
    "redactions": 0,
    "llm": OPENAI,
}
RESULT = {
    "ready_for_rca": True,
    "ai_reviewed": True,
    "summary": "ok",
    "proceed_warnings": [],
    "redactions": 0,
    "items": [],
    "follow_up_questions": [],
    "llm": OPENAI,
    "vision_llm": None,
}
REPORT = {
    "summary": "The gate merged companies.",
    "root_cause": "candidate_ids reads parent_id.",
    "confidence": "high",
    "hypotheses": [],
    "suggested_fix": "Use the company's own id.",
    "not_proven": [],
    "next_checks": [],
    "files_read": [],
    "refs": [],
    "related_pull_requests": [],
    "warnings": [],
    "redactions": 0,
    "rounds": 1,
    "llm": [OPENAI, OPENAI],
    "markdown": "# Root cause analysis\n",
}


class FakeResponse:
    def __init__(self, data: Any) -> None:
        self._data = data

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self._data


class Api:
    def __init__(self) -> None:
        self.posts: list[tuple[str, Any]] = []
        health = {"status": "ok", "dev_mode": True, "openai_configured": True}
        self.routes: dict[tuple[str, str], Any] = {
            ("GET", "/health"): {**health, "providers": ["openai"]},
            ("GET", "/tickets"): [
                {"key": "PAY-101", "title": TICKET["title"], "status": "To Do", "project": "PAY"}
            ],
            ("GET", "/tickets/in-progress"): [],
            ("GET", "/tickets/PAY-101"): TICKET,
            ("GET", "/tickets/PAY-101/code-repos"): {
                "source": "sample",
                "repos": ["ai-supervisor"],
                "providers": ["openai"],
            },
            ("POST", "/tickets/PAY-101/evidence/culprit"): ANALYSIS,
            ("POST", "/tickets/PAY-101/trace-chat"): CHAT,
            ("POST", "/tickets/PAY-101/rca"): REPORT,
        }

    def __call__(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        path = "/" + url.split("://", 1)[1].split("/", 1)[1]
        if method == "POST":
            self.posts.append((path, kwargs.get("json")))
        return FakeResponse(self.routes[(method, path)])

    def to(self, suffix: str) -> list[Any]:
        return [body for path, body in self.posts if path.endswith(suffix)]


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Api:
    fake = Api()
    monkeypatch.setattr(httpx, "request", fake)
    return fake


def checked(**extra: Any) -> AppTest:
    """Checklist mode with the evidence already checked (brief and result in session state)."""
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state["brief"] = BRIEF
    at.session_state["brief_key"] = "PAY-101"
    at.session_state["evidence_result"] = RESULT
    for name, value in extra.items():
        at.session_state[name] = value
    at.run()
    assert not at.exception
    return at


def button(at: AppTest, label: str) -> Any:
    return next(b for b in at.button if b.label == label)


def has_button(at: AppTest, label: str) -> bool:
    return any(b.label == label for b in at.button)


def text(at: AppTest) -> str:
    return " ".join(m.value for m in at.markdown)


def find_culprit(at: AppTest) -> AppTest:
    at.text_area(key="text_PAY-101_0").set_value("INFO gate candidate_ids=[10417, 10417]")
    at.text_area(key="evid_ctx_PAY-101").set_value("stage 12302")
    at.run()
    return button(at, "Find culprit from evidence").click().run()


def test_the_culprit_step_appears_only_after_the_evidence_check(api: Api) -> None:
    fresh = AppTest.from_file(str(APP), default_timeout=30)
    fresh.session_state["brief"] = BRIEF
    fresh.session_state["brief_key"] = "PAY-101"
    fresh.run()
    assert not has_button(fresh, "Find culprit from evidence")
    at = checked()
    assert has_button(at, "Find culprit from evidence")
    assert any("Find the culprit" in h.value for h in at.subheader)


def test_without_evidence_text_nothing_is_sent(api: Api) -> None:
    at = checked()
    button(at, "Find culprit from evidence").click().run()
    assert at.error and "at least one" in at.error[0].value.lower()
    assert api.to("/evidence/culprit") == []


def test_find_culprit_posts_the_evidence_and_shows_suspects_and_the_chat(api: Api) -> None:
    at = find_culprit(checked())
    assert not at.exception
    (body,) = api.to("/evidence/culprit")
    assert body["context"] == "stage 12302"
    assert body["evidence"][0]["content"].startswith("INFO gate")
    shown = text(at)
    assert "company resolution" in shown and "one id repeated" in shown
    assert "What the planner received" in shown
    assert any("Screenshots (1)" in w.value for w in at.warning)
    assert len(at.chat_input) == 1  # the chat is in this tab only (the trace tab has none)
    assert has_button(at, "Confirm culprit")
    assert at.session_state["analysis_source"] == "evidence"


def test_the_chat_tells_the_api_it_is_about_evidence(api: Api) -> None:
    at = find_culprit(checked())
    at.chat_input[0].set_value("it is company resolution").run()
    assert not at.exception
    (chat,) = api.to("/trace-chat")
    assert chat["source"] == "evidence" and chat["digest"] == ANALYSIS["digest"]
    assert at.session_state["trace_suspects"][0]["confidence"] == "high"


def test_confirming_then_generating_the_rca_works_from_checklist_mode(api: Api) -> None:
    at = find_culprit(checked())
    button(at, "Confirm culprit").click().run()
    assert at.session_state["confirmed_culprit"]["stage"] == "company resolution"
    assert any("Culprit confirmed" in s.value for s in at.success)
    at.checkbox(key="rca_consent_PAY-101").check().run()
    button(at, "Generate RCA").click().run()
    assert not at.exception
    (rca,) = api.to("/rca")
    assert rca["digest"] == ANALYSIS["digest"] and rca["allow_code_to_ai"] is True
    assert rca["culprit"]["stage"] == "company resolution"
    assert "candidate_ids reads parent_id." in text(at)


def test_the_trace_tab_chat_still_says_traces(api: Api) -> None:
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state["trace_key"] = "PAY-101"
    at.session_state["trace_analysis"] = {**ANALYSIS, "traces": []}
    at.session_state["trace_suspects"] = [SUSPECT]
    at.session_state["trace_turns"] = []
    at.run()
    at.chat_input[0].set_value("hello").run()
    assert api.to("/trace-chat")[0]["source"] == "traces"


def test_an_evidence_analysis_is_not_shown_in_the_trace_tab_too(api: Api) -> None:
    at = checked(
        trace_key="PAY-101",
        trace_analysis=ANALYSIS,
        trace_suspects=[SUSPECT],
        trace_turns=[],
        analysis_source="evidence",
    )
    assert (
        len(at.chat_input) == 1 and len([b for b in at.button if b.label == "Confirm culprit"]) == 1
    )


def test_the_analysis_is_cleared_when_the_ticket_changes(api: Api) -> None:
    at = checked(
        trace_key="OTHER-1", trace_analysis=ANALYSIS, trace_turns=[], analysis_source="evidence"
    )
    assert "trace_analysis" not in at.session_state
    assert "analysis_source" not in at.session_state


def test_an_api_error_is_shown_and_the_page_stays(
    api: Api, monkeypatch: pytest.MonkeyPatch
) -> None:
    at = checked()
    at.text_area(key="text_PAY-101_0").set_value("INFO something")
    at.run()

    def failing(method: str, url: str, **kwargs: Any) -> FakeResponse:
        raise httpx.ConnectError("down")

    monkeypatch.setattr(httpx, "request", failing)
    button(at, "Find culprit from evidence").click().run()
    assert at.error and "Cannot reach the API" in at.error[0].value
    assert "trace_analysis" not in at.session_state
