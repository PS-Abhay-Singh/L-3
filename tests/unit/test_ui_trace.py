from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from rca_agent.ui import helpers

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "src" / "rca_agent" / "ui" / "app.py"
SAMPLES = ROOT / "data" / "sample_tickets"
TICKET = json.loads((SAMPLES / "PAY-101.json").read_text(encoding="utf-8"))

SUSPECT = {
    "stage": "company resolution",
    "observation_ids": ["aaaaaaaaaaaaaaa2"],
    "evidence": ["candidate ids all 10417"],
    "why": "one id repeated three times",
    "confidence": "medium",
    "check_next": ["Open gate.company_resolution in Langfuse"],
}
OPENAI = {
    "provider": "openai",
    "fallback_used": False,
    "fallback_reason": None,
    "attempts": [{"provider": "openai", "ok": True, "error": None}],
}
ANALYSIS = {
    "summary": "Company resolution looks wrong.",
    "suspects": [SUSPECT],
    "ready_for_phase3": True,
    "missing_info": ["What the planner received"],
    "traces": [
        {
            "file": "t.json",
            "trace_id": "7c67",
            "session_id": "stage-session-12302",
            "name": "chat",
            "steps": 9,
            "total_latency_s": 40.0,
            "outcome": "interrupt (early-company-selection-1)",
        }
    ],
    "warnings": ["other.json: not a Langfuse trace export, ignored."],
    "digest": "TRACE 7c67 ...",
    "redactions": 1,
    "llm": OPENAI,
}
FALLBACK = {
    "provider": "nvidia",
    "fallback_used": True,
    "fallback_reason": "openai failed (rate limit)",
    "attempts": [
        {"provider": "openai", "ok": False, "error": "rate limit"},
        {"provider": "nvidia", "ok": True, "error": None},
    ],
}
CHAT = {
    "reply": "Agreed, the ids repeat.",
    "suspects": [{**SUSPECT, "confidence": "high"}],
    "ready_for_phase3": True,
    "questions": ["Was it the customer's own company?"],
    "warnings": [],
    "redactions": 0,
    "llm": FALLBACK,
}


class FakeResponse:
    def __init__(self, data: Any) -> None:
        self._data = data

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self._data


@pytest.fixture
def posts(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, Any]]:
    recorded: list[tuple[str, Any]] = []
    routes: dict[tuple[str, str], Any] = {
        ("GET", "/health"): {
            "status": "ok",
            "dev_mode": True,
            "openai_configured": True,
            "providers": ["openai"],
        },
        ("GET", "/tickets"): [
            {"key": "PAY-101", "title": TICKET["title"], "status": "To Do", "project": "PAY"}
        ],
        ("GET", "/tickets/PAY-101"): TICKET,
        ("GET", "/tickets/PAY-101/code-repos"): {
            "source": "sample",
            "repos": [],
            "providers": ["openai"],
        },
        ("POST", "/tickets/PAY-101/trace-analysis"): ANALYSIS,
        ("POST", "/tickets/PAY-101/trace-chat"): CHAT,
    }

    def fake_request(method: str, url: str, **kwargs: Any) -> FakeResponse:
        path = "/" + url.split("://", 1)[1].split("/", 1)[1]
        if method == "POST":
            recorded.append((path, kwargs.get("json")))
        return FakeResponse(routes[(method, path)])

    monkeypatch.setattr(httpx, "request", fake_request)
    return recorded


def trace_mode() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=30).run()  # no brief needed
    assert not at.exception
    return at


def seeded(**extra: Any) -> AppTest:
    """Trace mode with an analysis already in session state (a file upload cannot be simulated)."""
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state["trace_key"] = "PAY-101"
    at.session_state["trace_analysis"] = ANALYSIS
    at.session_state["trace_suspects"] = ANALYSIS["suspects"]
    at.session_state["trace_ready"] = True
    at.session_state["trace_turns"] = []
    for name, value in extra.items():
        at.session_state[name] = value
    at.run()
    assert not at.exception
    return at


def button(at: AppTest, label: str) -> Any:
    return next(b for b in at.button if b.label == label)


def test_trace_mode_needs_no_brief_and_has_uploader_and_context(
    posts: list[tuple[str, Any]],
) -> None:
    at = trace_mode()
    uploader = at.get("file_uploader")[0].proto
    assert uploader.multiple_files is True and list(uploader.type) == [".json"]
    at.text_area(key="trace_ctx_PAY-101")
    assert not any(b.label == "Check evidence" for b in at.button)
    assert posts == []


def test_analyze_without_files_shows_error_and_posts_nothing(posts: list[tuple[str, Any]]) -> None:
    at = trace_mode()
    button(at, "Analyze traces").click().run()
    assert at.error and "Upload at least one" in at.error[0].value
    assert posts == []


def test_analyze_posts_traces_and_shows_the_result(
    posts: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = {"traces": [{"name": "t.json", "content": "{}"}], "context": "ctx"}
    monkeypatch.setattr(helpers, "build_trace_request", lambda state, key: sent)
    at = trace_mode()
    button(at, "Analyze traces").click().run()
    assert not at.exception
    assert posts[-1] == ("/tickets/PAY-101/trace-analysis", sent)
    text = " ".join(m.value for m in at.markdown)
    assert "company resolution" in text and "one id repeated three times" in text
    assert "aaaaaaaaaaaaaaa2" in text and "Open gate.company_resolution" in text
    assert "What the planner received" in text and "stage-session-12302" in text
    assert any("not a Langfuse trace export" in w.value for w in at.warning)
    assert any("Answered by OpenAI" in i.value for i in at.info)
    assert any("Ready for Phase 3" in s.value for s in at.success)


def test_not_ready_analysis_says_what_to_do_next(posts: list[tuple[str, Any]]) -> None:
    at = seeded(trace_ready=False)
    assert not any("Ready for Phase 3" in s.value for s in at.success)
    assert any("Not ready for Phase 3" in w.value for w in at.warning)


def test_chat_turn_posts_history_and_updates_suspects(posts: list[tuple[str, Any]]) -> None:
    at = seeded()
    at.chat_input[0].set_value("it is company resolution, not the planner").run()
    assert not at.exception
    path, body = posts[-1]
    assert path == "/tickets/PAY-101/trace-chat"
    assert body["message"] == "it is company resolution, not the planner"
    assert body["digest"] == ANALYSIS["digest"] and body["history"] == []
    assert body["suspects"] == ANALYSIS["suspects"]
    assert at.session_state["trace_suspects"][0]["confidence"] == "high"
    text = " ".join(m.value for m in at.markdown)
    assert "Agreed, the ids repeat." in text and "customer's own company" in text
    assert any("NVIDIA fallback" in w.value for w in at.warning)
    # the second message carries the first exchange as history
    at.chat_input[0].set_value("and the formatter?").run()
    history = posts[-1][1]["history"]
    assert [t["role"] for t in history] == ["user", "assistant"]
    assert set(history[0]) == {"role", "content"}


def test_chat_api_error_keeps_the_conversation(
    posts: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    def failing(method: str, url: str, **kwargs: Any) -> FakeResponse:
        raise httpx.ConnectError("down")

    at = seeded()
    monkeypatch.setattr(httpx, "request", failing)
    at.chat_input[0].set_value("hello").run()
    assert at.error and "Cannot reach the API" in at.error[0].value
    assert at.session_state["trace_turns"] == []


def test_confirm_culprit_stores_the_phase3_starting_point(posts: list[tuple[str, Any]]) -> None:
    at = seeded(
        trace_turns=[
            {"role": "user", "content": "it is company resolution"},
            {"role": "assistant", "content": "agreed"},
        ]
    )
    button(at, "Confirm culprit").click().run()
    assert not at.exception
    confirmed = at.session_state["confirmed_culprit"]
    assert confirmed["stage"] == "company resolution"
    assert confirmed["session_ids"] == ["stage-session-12302"]
    assert confirmed["engineer_notes"] == ["it is company resolution"]
    assert any("Culprit confirmed" in s.value for s in at.success)
    assert posts == []  # confirming is local; Phase 3 is not built yet


def test_no_suspects_means_nothing_to_confirm(posts: list[tuple[str, Any]]) -> None:
    at = seeded(trace_suspects=[], trace_ready=False)
    assert not any(b.label == "Confirm culprit" for b in at.button)


def test_trace_state_is_cleared_when_the_ticket_changes(posts: list[tuple[str, Any]]) -> None:
    at = seeded(trace_key="OTHER-1", confirmed_culprit={"stage": "x"})
    assert "trace_analysis" not in at.session_state
    assert "confirmed_culprit" not in at.session_state
