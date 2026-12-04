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
PLAIN = (ROOT / "tests" / "fixtures" / "plain.log").read_text(encoding="utf-8")
FIRST_ITEM = BRIEF["evidence_needed"][0]["item"]

CHECK_RESULT = {
    "items": [
        {
            "checklist_item": FIRST_ITEM,
            "status": "needs_more",
            "detected_format": "plain_log",
            "findings": ["f1"],
            "problems": ["p1"],
        }
    ],
    "follow_up_questions": ["Please add the gateway logs"],
    "ready_for_rca": False,
    "ai_reviewed": False,
    "redactions": 2,
    "summary": "0 of 4 items ok",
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
        ("GET", "/health"): {"status": "ok", "dev_mode": True, "openai_configured": False},
        ("GET", "/tickets"): [
            {"key": "PAY-101", "title": TICKET["title"], "status": "To Do", "project": "PAY"}
        ],
        ("GET", "/tickets/PAY-101"): TICKET,
        ("POST", "/tickets/PAY-101/brief"): BRIEF,
        ("POST", "/tickets/PAY-101/evidence/check"): CHECK_RESULT,
    }

    def fake_request(method: str, url: str, **kwargs: Any) -> FakeResponse:
        path = url.split("://", 1)[1].split("/", 1)[1]
        path = "/" + path
        if method == "POST":
            recorded.append((path, kwargs.get("json")))
        return FakeResponse(routes[(method, path)])

    monkeypatch.setattr(httpx, "request", fake_request)
    return recorded


def open_with_brief() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    at.sidebar.button[0].click().run()  # Analyze ticket
    assert not at.exception
    return at


def check_button(at: AppTest) -> Any:
    return next(b for b in at.button if b.label == "Check evidence")


def test_evidence_step_renders_and_shows_verdicts(posts: list[tuple[str, Any]]) -> None:
    at = open_with_brief()
    at.text_area(key="text_PAY-101_0").set_value(PLAIN)
    at.text_input(key="example_id_PAY-101").set_value("req-123")
    check_button(at).click().run()
    assert not at.exception

    path, body = posts[-1]
    assert path == "/tickets/PAY-101/evidence/check"
    assert body["evidence"][0] == {
        "checklist_item": FIRST_ITEM,
        "content": PLAIN,
        "parts": [],
        "source": "pasted",
        "skipped": False,
        "skip_reason": None,
    }
    assert body["example_id"] == "req-123"
    assert body["brief"]["problem"] == BRIEF["problem"]

    text = " ".join(m.value for m in at.markdown)
    assert "p1" in text and "Please add the gateway logs" in text and "Needs more" in text
    warnings = " ".join(w.value for w in at.warning)
    assert "AI review was skipped" in warnings


def test_skipped_item_is_sent_with_reason(posts: list[tuple[str, Any]]) -> None:
    at = open_with_brief()
    at.checkbox(key="skip_PAY-101_0").check().run()  # the reason box appears after this rerun
    at.text_input(key="skip_reason_PAY-101_0").set_value("no access")
    check_button(at).click().run()
    _, body = posts[-1]
    assert body["evidence"][0]["skipped"] is True
    assert body["evidence"][0]["skip_reason"] == "no access"


def test_bad_window_text_shows_error_and_posts_nothing(posts: list[tuple[str, Any]]) -> None:
    at = open_with_brief()
    before = len(posts)
    at.text_input(key="win_start_PAY-101").set_value("garbage")
    check_button(at).click().run()
    assert at.error and "YYYY-MM-DD HH:MM" in at.error[0].value
    assert len(posts) == before


def test_oversized_paste_shows_short_error_and_posts_nothing(
    posts: list[tuple[str, Any]],
) -> None:
    at = open_with_brief()
    before = len(posts)
    at.text_area(key="text_PAY-101_0").set_value("x" * 1_000_001)
    check_button(at).click().run()
    assert at.error and "1 MB" in at.error[0].value
    assert len(posts) == before


FALLBACK_LLM = {
    "provider": "nvidia",
    "fallback_used": True,
    "fallback_reason": "openai failed (rate limit)",
    "attempts": [
        {"provider": "openai", "ok": False, "error": "rate limit"},
        {"provider": "nvidia", "ok": True, "error": None},
    ],
}


def test_ui_shows_fallback_warning_under_brief(
    posts: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = httpx.request

    def fake(method: str, url: str, **kwargs: Any) -> Any:
        if method == "POST" and url.endswith("/brief"):
            return FakeResponse({**BRIEF, "llm": FALLBACK_LLM})
        if method == "GET" and url.endswith("/health"):
            return FakeResponse(
                {
                    "status": "ok",
                    "dev_mode": True,
                    "openai_configured": True,
                    "providers": ["openai", "nvidia"],
                    "fallback_configured": True,
                }
            )
        return real(method, url, **kwargs)

    monkeypatch.setattr(httpx, "request", fake)
    at = open_with_brief()
    assert any("NVIDIA fallback" in w.value for w in at.warning)
    assert any("OpenAI, then NVIDIA fallback" in c.value for c in at.sidebar.caption)


def test_ui_no_provider_warning_only_when_none_configured(
    posts: list[tuple[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    real = httpx.request

    def with_health(health: dict[str, Any]) -> None:
        def fake(method: str, url: str, **kwargs: Any) -> Any:
            if method == "GET" and url.endswith("/health"):
                return FakeResponse({"status": "ok", "dev_mode": True, **health})
            return real(method, url, **kwargs)

        monkeypatch.setattr(httpx, "request", fake)

    with_health({"openai_configured": False, "providers": []})
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert any("No AI key" in w.value for w in at.sidebar.warning)

    with_health({"openai_configured": False, "providers": ["nvidia"]})
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.sidebar.warning


def test_uploader_takes_many_files_including_screenshots(posts: list[tuple[str, Any]]) -> None:
    at = open_with_brief()
    uploader = at.get("file_uploader")[0].proto
    assert uploader.multiple_files is True
    assert {".png", ".jpg", ".jpeg", ".json", ".log"} <= set(uploader.type)


def test_typed_evidence_survives_using_the_trace_tab(posts: list[tuple[str, Any]]) -> None:
    at = open_with_brief()
    at.text_area(key="text_PAY-101_0").set_value(PLAIN)
    next(b for b in at.button if b.label == "Analyze traces").click().run()
    assert at.text_area(key="text_PAY-101_0").value == PLAIN
    check_button(at).click().run()
    assert posts[-1][1]["evidence"][0]["content"] == PLAIN
