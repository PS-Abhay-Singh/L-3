from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from rca_agent.config import Settings

SAMPLES = Path(__file__).resolve().parents[1] / "data" / "sample_tickets"


@pytest.fixture
def dev_settings() -> Settings:
    return Settings(_env_file=None, dev_mode=True, sample_tickets_dir=SAMPLES)  # type: ignore[call-arg]


@pytest.fixture
def jira_settings() -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        dev_mode=False,
        jira_base_url="https://example.atlassian.net",
        jira_email="me@example.com",
        jira_api_token="test-token",  # noqa: S106
        jira_projects="PAY, OPS",
        jira_todo_statuses="To Do",
    )


@pytest.fixture
def fake_openai() -> Callable[[Any], tuple[Any, list[dict[str, Any]]]]:
    """Factory: fake_openai(message) -> (client, recorded_parse_calls).

    `message` is what `completions.parse` returns as choices[0].message.
    """

    def make(message: Any) -> tuple[Any, list[dict[str, Any]]]:
        calls: list[dict[str, Any]] = []

        class _Completions:
            async def parse(self, **kwargs: Any) -> Any:
                calls.append(kwargs)
                return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        return SimpleNamespace(chat=SimpleNamespace(completions=_Completions())), calls

    return make
