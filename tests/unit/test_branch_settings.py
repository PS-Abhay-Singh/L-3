"""CODE_BRANCH, REPO_BRANCH_MAP and which branch a repo is read at."""

from __future__ import annotations

import pytest

from rca_agent.config import Settings
from rca_agent.integrations.code_source import branch_for


def make(**extra: object) -> Settings:
    return Settings(_env_file=None, **extra)  # type: ignore[call-arg]


def test_by_default_no_branch_is_set() -> None:
    settings = make()
    assert settings.code_branch == "" and settings.repo_branch_map == {}
    assert branch_for(settings, "repo", None) is None  # today's behaviour: the default branch


def test_the_request_branch_wins_over_everything() -> None:
    settings = make(code_branch="env-branch", repo_branch_map={"repo": "map-branch"})
    assert branch_for(settings, "repo", "ui-branch") == "ui-branch"


def test_a_repo_entry_beats_the_global_branch() -> None:
    settings = make(code_branch="env-branch", repo_branch_map={"repo": "map-branch"})
    assert branch_for(settings, "repo", None) == "map-branch"
    assert branch_for(settings, "other", None) == "env-branch"


@pytest.mark.parametrize("blank", ["", "   ", None])
def test_blank_values_count_as_not_set(blank: str | None) -> None:
    assert branch_for(make(code_branch="env-branch"), "repo", blank) == "env-branch"


def test_the_branch_name_may_contain_slashes_and_is_trimmed() -> None:
    settings = make(code_branch=" backup/prod/from-2026-11-18 ")
    assert branch_for(settings, "repo", None) == "backup/prod/from-2026-11-18"


def test_the_map_can_be_given_as_json_in_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("REPO_BRANCH_MAP", '{"a": "x/y", "b": "z"}')
    assert Settings(_env_file=None).repo_branch_map == {"a": "x/y", "b": "z"}  # type: ignore[call-arg]
