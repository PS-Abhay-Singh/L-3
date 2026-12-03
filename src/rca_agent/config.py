"""Settings loaded from environment variables / .env. Secrets never have defaults."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        # `OPENAI_API_KEY=` (blank) must mean "not set", not an empty secret.
        env_ignore_empty=True,
    )

    dev_mode: bool = True
    sample_tickets_dir: Path = PROJECT_ROOT / "data" / "sample_tickets"

    openai_api_key: SecretStr | None = None
    openai_model: str = "gpt-4o-mini"

    jira_base_url: str = ""
    jira_email: str = ""
    jira_api_token: SecretStr | None = None
    jira_projects: Annotated[list[str], NoDecode] = []
    jira_todo_statuses: Annotated[list[str], NoDecode] = ["To Do"]
    # Optional filters
    jira_board_id: int | None = None  # list issues through this board (agile API)
    jira_only_my_tickets: bool = False  # adds: assignee = currentUser()
    jira_issue_types: Annotated[list[str], NoDecode] = []  # e.g. Bug

    bitbucket_workspace: str = ""
    bitbucket_email: str = ""
    bitbucket_api_token: SecretStr | None = None
    # Jira project key -> Bitbucket repo slugs. A single string is accepted too.
    project_repo_map: dict[str, list[str]] = {}

    rca_api_url: str = "http://localhost:8000"

    # gpt-4o-mini has a limited context window: cap what we send.
    max_description_chars: int = 6000
    max_comment_chars: int = 1500
    max_comments: int = 20

    @field_validator("jira_projects", "jira_todo_statuses", "jira_issue_types", mode="before")
    @classmethod
    def _split_csv(cls, v: object) -> object:
        if isinstance(v, str):
            return [p.strip() for p in v.split(",") if p.strip()]
        return v

    @field_validator("project_repo_map", mode="before")
    @classmethod
    def _repo_map_values_to_lists(cls, v: object) -> object:
        if isinstance(v, dict):
            return {k: [val] if isinstance(val, str) else val for k, val in v.items()}
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
