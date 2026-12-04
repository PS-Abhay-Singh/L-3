from __future__ import annotations

import pytest

from rca_agent.config import PROJECT_ROOT, Settings


def test_repo_map_accepts_lists_and_single_strings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PROJECT_REPO_MAP", '{"AI": ["ai-supervisor", "rag-agent-api"], "X": "one"}')
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.project_repo_map == {"AI": ["ai-supervisor", "rag-agent-api"], "X": ["one"]}


def test_blank_values_mean_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "")
    monkeypatch.setenv("JIRA_API_TOKEN", "")
    monkeypatch.setenv("JIRA_BOARD_ID", "")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.openai_api_key is None
    assert s.jira_api_token is None
    assert s.jira_board_id is None


def test_jira_filter_settings_parse(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JIRA_BOARD_ID", "266")
    monkeypatch.setenv("JIRA_ONLY_MY_TICKETS", "true")
    monkeypatch.setenv("JIRA_ISSUE_TYPES", "Bug, Task")
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.jira_board_id == 266
    assert s.jira_only_my_tickets is True
    assert s.jira_issue_types == ["Bug", "Task"]


def test_env_example_loads_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("OPENAI_API_KEY", "JIRA_API_TOKEN", "PROJECT_REPO_MAP", "DEV_MODE"):
        monkeypatch.delenv(name, raising=False)
    s = Settings(_env_file=PROJECT_ROOT / ".env.example")  # type: ignore[call-arg]
    assert s.jira_projects and s.jira_todo_statuses
    assert s.openai_api_key is None
    assert all(isinstance(v, list) for v in s.project_repo_map.values())
