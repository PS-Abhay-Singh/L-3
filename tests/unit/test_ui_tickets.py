"""The ticket lists (To Do and In Progress), the progress strip and the report summary row."""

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
PAY = json.loads((SAMPLES / "PAY-101.json").read_text(encoding="utf-8"))
AI = json.loads((SAMPLES / "AI-102.json").read_text(encoding="utf-8"))
BRIEF = json.loads((SAMPLES / "PAY-101.brief.json").read_text(encoding="utf-8"))

TODO = [
    {"key": "PAY-101", "title": PAY["title"], "status": "To Do", "project": "PAY"},
    {"key": "PAY-102", "title": "Refund fails twice", "status": "To Do", "project": "PAY"},
]
PROGRESS = [{"key": "AI-102", "title": AI["title"], "status": "In Progress", "project": "AI"}]
HEALTH = {"status": "ok", "dev_mode": True, "openai_configured": True, "providers": ["openai"]}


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
        self.routes: dict[tuple[str, str], Any] = {
            ("GET", "/health"): HEALTH,
            ("GET", "/tickets"): TODO,
            ("GET", "/tickets/in-progress"): PROGRESS,
            ("GET", "/tickets/PAY-101"): PAY,
            ("GET", "/tickets/AI-102"): AI,
            ("POST", "/tickets/PAY-101/brief"): BRIEF,
            ("POST", "/tickets/AI-102/brief"): BRIEF,
        }

    def __call__(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        path = "/" + url.split("://", 1)[1].split("/", 1)[1]
        if method == "POST":
            self.posts.append((path, kwargs.get("json")))
        return FakeResponse(self.routes[(method, path)])  # a missing route raises KeyError


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch) -> Api:
    fake = Api()
    monkeypatch.setattr(httpx, "request", fake)
    return fake


def start() -> AppTest:
    at = AppTest.from_file(str(APP), default_timeout=30).run()
    assert not at.exception
    return at


def pick_in_progress(at: AppTest) -> AppTest:
    at.sidebar.radio(key="ticket_list").set_value("in_progress")
    return at.run()


def test_the_sidebar_offers_both_lists_with_counts_and_starts_on_to_do(api: Api) -> None:
    at = start()
    lists = at.sidebar.radio(key="ticket_list")
    assert lists.options == ["To Do (2)", "In Progress, mine (1)"]
    assert lists.value == "todo"
    assert at.sidebar.selectbox(key="ticket_pick_todo").options[0].startswith("PAY-101")
    assert at.sidebar.button[0].label == "Analyze ticket"  # still the first sidebar button


def test_switching_to_in_progress_shows_those_tickets_and_opens_one(api: Api) -> None:
    at = pick_in_progress(start())
    pick = at.sidebar.selectbox(key="ticket_pick_in_progress")
    assert [o.split(" - ")[0] for o in pick.options] == ["AI-102"]
    assert any("AI-102" in h.value for h in at.subheader)
    assert any(":blue-badge[In Progress]" in m.value for m in at.markdown)
    assert "Picked this up" in " ".join(t.value for t in at.text)


def test_analyze_ticket_works_for_an_in_progress_ticket(api: Api) -> None:
    at = pick_in_progress(start())
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert api.posts[-1][0] == "/tickets/AI-102/brief"


def test_the_search_box_narrows_the_list(api: Api) -> None:
    at = start()
    at.sidebar.text_input(key="ticket_filter").set_value("refund").run()
    options = at.sidebar.selectbox(key="ticket_pick_todo").options
    assert [o.split(" - ")[0] for o in options] == ["PAY-102"]


def test_a_search_with_no_match_says_so_and_keeps_the_page(api: Api) -> None:
    at = start()
    at.sidebar.text_input(key="ticket_filter").set_value("zzz").run()
    assert not at.exception
    assert any("No tickets match" in i.value for i in at.sidebar.info)


def test_an_empty_in_progress_list_says_so(api: Api) -> None:
    api.routes[("GET", "/tickets/in-progress")] = []
    at = start()
    assert at.sidebar.radio(key="ticket_list").options[1] == "In Progress, mine (0)"
    at = pick_in_progress(at)
    assert not at.exception
    assert any("No In Progress tickets" in i.value for i in at.sidebar.info)


def test_an_older_api_without_the_in_progress_route_still_works(
    api: Api,
) -> None:
    del api.routes[("GET", "/tickets/in-progress")]  # the fake raises KeyError for it
    at = start()
    assert at.sidebar.radio(key="ticket_list").options == ["To Do (2)"]
    assert any("restart the API" in c.value for c in at.sidebar.caption)
    assert not at.sidebar.warning


def test_the_progress_strip_starts_at_adding_evidence(api: Api) -> None:
    at = start()
    text = " ".join(m.value for m in at.markdown)
    for label in ("Pick ticket", "Add evidence", "Confirm culprit", "Generate RCA"):
        assert label in text
    assert any("Analyze traces" in i.value for i in at.info)


def test_the_progress_strip_moves_on_with_the_flow(api: Api) -> None:
    at = AppTest.from_file(str(APP), default_timeout=30)
    at.session_state["trace_key"] = "PAY-101"
    at.session_state["trace_analysis"] = {
        "summary": "s",
        "suspects": [],
        "ready_for_phase3": False,
        "missing_info": [],
        "traces": [],
        "warnings": [],
        "digest": "d",
        "redactions": 0,
        "llm": None,
    }
    at.session_state["confirmed_culprit"] = {"stage": "x"}
    at.run()
    html = " ".join(m.value for m in at.markdown)
    assert html.count("step done") == 3 and html.count("step current") == 1


def test_refresh_clears_the_server_cache_and_reloads_the_lists(api: Api) -> None:
    api.routes[("POST", "/cache/clear")] = {"cleared": True}
    at = start()
    refresh = next(b for b in at.sidebar.button if b.label == "Refresh from Jira")
    refresh.click().run()
    assert not at.exception
    assert [p for p, _ in api.posts] == ["/cache/clear"]
    assert any("Refreshed" in t.value for t in at.toast)


def test_a_failed_refresh_is_shown_and_the_page_stays(api: Api) -> None:
    at = start()  # the fake has no /cache/clear route (an older API): it raises
    next(b for b in at.sidebar.button if b.label == "Refresh from Jira").click().run()
    assert not at.exception and at.error
