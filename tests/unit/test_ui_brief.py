"""The branch picker, the code-grounded brief and its banners (Streamlit AppTest, fake API)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[2]
APP = ROOT / "src" / "rca_agent" / "ui" / "app.py"
SAMPLES = ROOT / "data" / "sample_tickets"
PAY = json.loads((SAMPLES / "PAY-101.json").read_text(encoding="utf-8"))
BRIEF = json.loads((SAMPLES / "PAY-101.brief.json").read_text(encoding="utf-8"))

BRANCH = "backup/prod/from-2026-11-18"
TODO = [{"key": "PAY-101", "title": PAY["title"], "status": "To Do", "project": "PAY"}]
HEALTH = {
    "status": "ok",
    "dev_mode": True,
    "openai_configured": True,
    "providers": ["openai"],
    "code_source": "bitbucket",
}
CITATION = {
    "repo": "pay-api",
    "path": "refunds/retry.py",
    "start_line": 40,
    "end_line": 44,
    "quote": "retry_refund",
}
CODE_BRIEF = {
    **BRIEF,
    "mode": "code",
    "refs": [f"pay-api@{BRANCH}@abc1234"],
    "files_read": [
        {
            "repo": "pay-api",
            "path": "refunds/retry.py",
            "ref": BRANCH,
            "start_line": 1,
            "end_line": 80,
        }
    ],
    "code_facts": [{"statement": "Refunds are retried twice.", "code": [CITATION]}],
    "evidence_needed": [
        {"item": "Refund service logs", "why": "Shows the retries.", "steps": ["Open the logs"]}
    ],
    "evidence_refs": [
        {"item": "Refund service logs", "search_for": ["refund retry failed"], "code": [CITATION]}
    ],
    "warnings": ["Dropped the citation pay-api/x.py:1-2: that file was not read."],
}


def listing() -> dict[str, Any]:
    entry = {"name": BRANCH, "commit": "abc1234567890def", "date": "2026-11-18T10:00:00"}
    return {
        "source": "bitbucket",
        "default_branch": BRANCH,
        "repos": [
            {"repo": "pay-api", "branches": [entry], "selected": None, "error": ""},
            {"repo": "pay-web", "branches": [], "selected": None, "error": ""},
        ],
    }


def status(branch: str) -> dict[str, Any]:
    data = listing()
    data["repos"][0]["selected"] = {"name": branch, "commit": "abc1234567890def", "date": ""}
    return data


class FakeResponse:
    def __init__(self, data: Any) -> None:
        self._data = data

    def raise_for_status(self) -> None:
        return None

    def json(self) -> Any:
        return self._data


class Api:
    def __init__(self, health: dict[str, Any] | None = None) -> None:
        self.posts: list[tuple[str, Any]] = []
        self.gets: list[str] = []
        self.routes: dict[tuple[str, str], Any] = {
            ("GET", "/health"): health or HEALTH,
            ("GET", "/tickets"): TODO,
            ("GET", "/tickets/in-progress"): [],
            ("GET", "/tickets/PAY-101"): PAY,
            ("GET", "/tickets/PAY-101/code-branches"): listing(),
            ("GET", f"/tickets/PAY-101/code-branches?branch={quote(BRANCH, safe='')}"): status(
                BRANCH
            ),
            ("POST", "/tickets/PAY-101/brief"): CODE_BRIEF,
        }

    def __call__(self, method: str, url: str, **kwargs: Any) -> FakeResponse:
        path = "/" + url.split("://", 1)[1].split("/", 1)[1]
        if method == "POST":
            self.posts.append((path, kwargs.get("json")))
        else:
            self.gets.append(path)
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


def analyze(at: AppTest) -> AppTest:
    next(b for b in at.sidebar.button if b.label == "Analyze ticket").click()
    return at.run()


def page_text(at: AppTest) -> str:
    parts = [m.value for m in at.markdown] + [c.value for c in at.caption]
    parts += (
        [s.value for s in at.success] + [w.value for w in at.warning] + [e.value for e in at.error]
    )
    parts += [c.value for c in at.code]
    return "\n".join(parts)


# --- the picker ----------------------------------------------------------------------------


def test_the_sidebar_has_the_code_panel_with_the_default_branch_selected(api: Api) -> None:
    at = start()
    assert at.sidebar.checkbox(key="use_code").value is True
    picker = at.sidebar.selectbox(key="code_branch")
    assert picker.options == [BRANCH] and picker.value == BRANCH
    assert at.sidebar.checkbox(key="brief_consent_PAY-101").value is False


def test_the_chosen_branch_shows_each_repos_commit_or_that_it_is_missing(api: Api) -> None:
    at = start()
    text = "\n".join(c.value for c in at.sidebar.caption)
    assert (
        "✅ pay-api: abc1234" in text and "⚠️ pay-web" in text and "not in this repository" in text
    )


def test_choosing_another_branch_checks_it_against_the_repos(api: Api) -> None:
    other = "release/2026-12"  # AppTest cannot type a new name, so it is offered in the list
    full = api.routes[("GET", "/tickets/PAY-101/code-branches")]
    full["repos"][0]["branches"].append({"name": other, "commit": "", "date": ""})
    api.routes[("GET", f"/tickets/PAY-101/code-branches?branch={quote(other, safe='')}")] = status(
        other
    )
    at = start()
    at.sidebar.selectbox(key="code_branch").set_value(other).run()
    assert not at.exception
    assert any(path.endswith(quote(other, safe="")) for path in api.gets)
    assert "✅ pay-api: abc1234" in "\n".join(c.value for c in at.sidebar.caption)


def test_branches_are_not_fetched_again_on_every_rerun(api: Api) -> None:
    at = start()
    at.run()
    at.run()
    listings = [g for g in api.gets if g == "/tickets/PAY-101/code-branches"]
    assert len(listings) == 1


# --- the brief -----------------------------------------------------------------------------


def test_analyze_needs_the_consent_box_and_sends_nothing_without_it(api: Api) -> None:
    at = analyze(start())
    assert api.posts == []
    assert any("Tick the box" in e.value for e in at.error)


def test_a_code_brief_sends_branch_hints_and_consent_and_shows_what_it_was_based_on(
    api: Api,
) -> None:
    at = start()
    at.sidebar.checkbox(key="brief_consent_PAY-101").check()
    at.sidebar.text_area(key="brief_hints_PAY-101").set_value("retry_refund")
    at = analyze(at.run())
    assert api.posts == [
        (
            "/tickets/PAY-101/brief",
            {"use_code": True, "allow_code_to_ai": True, "branch": BRANCH, "hints": "retry_refund"},
        )
    ]
    text = page_text(at)
    assert "Based on the code" in text and f"pay-api@{BRANCH}@abc1234" in text
    assert "Refunds are retried twice." in text and "pay-api/refunds/retry.py:40-44" in text
    assert "refund retry failed" in text  # the literal log message to search for
    assert "Not checked against the code" not in text


def test_the_warnings_of_a_code_brief_are_not_listed_on_the_page(api: Api) -> None:
    at = start()
    at.sidebar.checkbox(key="brief_consent_PAY-101").check()
    at = analyze(at.run())
    assert not any("Warnings" in e.label for e in at.expander)
    assert "that file was not read" not in page_text(at)
    assert "Based on the code" in page_text(at)  # the brief itself is still shown


def test_without_the_code_tick_the_brief_is_ticket_only_and_says_so(api: Api) -> None:
    api.routes[("POST", "/tickets/PAY-101/brief")] = BRIEF  # what the API sends for ticket-only
    at = start()
    at.sidebar.checkbox(key="use_code").uncheck()
    at = analyze(at.run())
    assert api.posts == [("/tickets/PAY-101/brief", None)]  # no body
    assert any("Not checked against the code" in w.value for w in at.warning)


def test_an_older_api_without_a_code_source_has_no_code_panel(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    old = Api(
        {"status": "ok", "dev_mode": True, "openai_configured": True, "providers": ["openai"]}
    )
    monkeypatch.setattr(httpx, "request", old)
    old.routes[("POST", "/tickets/PAY-101/brief")] = BRIEF
    at = start()
    assert not any(c.key == "use_code" for c in at.sidebar.checkbox)
    at = analyze(at)
    assert old.posts == [("/tickets/PAY-101/brief", None)]
