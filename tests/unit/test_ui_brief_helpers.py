"""Pure helpers behind the branch picker and the code-grounded brief in the UI."""

from __future__ import annotations

from typing import Any

import pytest

from rca_agent.models import BriefRequest
from rca_agent.ui.helpers import (
    branch_options,
    branch_status_lines,
    build_brief_request,
    build_rca_request,
    citation_label,
)

BRANCH = "backup/prod/from-2026-11-18"


def listing(default: str = "") -> dict[str, Any]:
    def entry(name: str, commit: str = "", date: str = "") -> dict[str, str]:
        return {"name": name, "commit": commit, "date": date}

    return {
        "source": "bitbucket",
        "default_branch": default,
        "repos": [
            {
                "repo": "a",
                "branches": [entry(BRANCH), entry("main")],
                "selected": None,
                "error": "",
            },
            {"repo": "b", "branches": [entry("main"), entry("dev")], "selected": None, "error": ""},
            {"repo": "c", "branches": [], "selected": None, "error": "HTTP 403"},
        ],
    }


# --- the request ---------------------------------------------------------------------------


def test_without_the_code_tick_there_is_no_body_so_the_brief_is_ticket_only() -> None:
    assert build_brief_request({"use_code": False}, "AI-1") is None
    assert build_brief_request({}, "AI-1") is None


def test_the_code_brief_needs_the_consent_box() -> None:
    with pytest.raises(ValueError, match="Tick the box"):
        build_brief_request({"use_code": True}, "AI-1")


def test_the_code_brief_request_carries_branch_hints_and_consent() -> None:
    state = {
        "use_code": True,
        "brief_consent_AI-1": True,
        "code_branch": f"  {BRANCH} ",
        "brief_hints_AI-1": "  look at gates  ",
    }
    body = build_brief_request(state, "AI-1")
    assert body == {
        "use_code": True,
        "allow_code_to_ai": True,
        "branch": BRANCH,
        "hints": "look at gates",
    }
    BriefRequest(**body)  # it matches the API model


def test_a_blank_branch_means_the_setting_or_default_branch() -> None:
    state = {"use_code": True, "brief_consent_AI-1": True, "code_branch": None}
    body = build_brief_request(state, "AI-1")
    assert body is not None and body["branch"] == ""


def test_hints_are_limited() -> None:
    state = {"use_code": True, "brief_consent_AI-1": True, "brief_hints_AI-1": "x" * 2001}
    with pytest.raises(ValueError, match="2000"):
        build_brief_request(state, "AI-1")


def test_the_rca_request_carries_the_chosen_branch_only_when_there_is_one() -> None:
    state: dict[str, Any] = {
        "confirmed_culprit": {"stage": "s"},
        "trace_analysis": {"digest": "d", "summary": "s"},
        "rca_consent_AI-1": True,
    }
    assert "branch" not in build_rca_request(state, "AI-1")
    body = build_rca_request({**state, "code_branch": f" {BRANCH} "}, "AI-1")
    assert body["branch"] == BRANCH


# --- the picker ----------------------------------------------------------------------------


def test_branch_options_are_unique_in_order_with_the_default_first() -> None:
    assert branch_options(listing()) == [BRANCH, "main", "dev"]
    assert branch_options(listing(default="release/1")) == ["release/1", BRANCH, "main", "dev"]
    assert branch_options(listing(default="main"))[0] == "main"
    assert branch_options({"repos": [], "default_branch": ""}) == []


def test_status_lines_say_which_repo_has_the_branch_and_at_which_commit() -> None:
    status = listing()
    status["repos"][0]["selected"] = {"name": BRANCH, "commit": "abc1234567890def", "date": ""}
    lines = branch_status_lines(status, BRANCH)
    assert lines[0].startswith("✅") and "a" in lines[0] and "abc1234" in lines[0]
    assert "abc1234567890def" not in lines[0]  # shortened
    assert lines[1].startswith("⚠️") and "b" in lines[1] and "not" in lines[1]
    assert lines[2].startswith("❌") and "HTTP 403" in lines[2]


def test_with_no_branch_the_status_says_default_branches_are_read() -> None:
    assert "default branch" in branch_status_lines(listing(), "")[0].lower()


def test_citation_labels_show_a_line_or_a_range() -> None:
    cite = {"repo": "r", "path": "p/x.py", "start_line": 4, "end_line": 9, "quote": ""}
    assert citation_label(cite) == "r/p/x.py:4-9"
    assert citation_label({**cite, "end_line": 4}) == "r/p/x.py:4"
