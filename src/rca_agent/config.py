"""Settings loaded from environment variables / .env. Secrets never have defaults."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, SecretStr, field_validator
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

    # Fallback provider, used through the OpenAI SDK when OpenAI cannot answer.
    nvidia_api_key: SecretStr | None = None
    nvidia_model: str = "meta/llama-3.3-70b-instruct"
    nvidia_base_url: str = "https://integrate.api.nvidia.com/v1"
    # Optional: a vision-capable NVIDIA model. Without it NVIDIA cannot read screenshots.
    nvidia_vision_model: str | None = None

    jira_base_url: str = ""
    jira_email: str = ""
    jira_api_token: SecretStr | None = None
    jira_projects: Annotated[list[str], NoDecode] = []
    jira_todo_statuses: Annotated[list[str], NoDecode] = ["To Do"]
    jira_in_progress_statuses: Annotated[list[str], NoDecode] = ["In Progress"]
    # Optional filters
    jira_board_id: int | None = None  # list issues through this board (agile API)
    jira_only_my_tickets: bool = False  # adds: assignee = currentUser()
    jira_issue_types: Annotated[list[str], NoDecode] = []  # e.g. Bug

    bitbucket_workspace: str = ""
    bitbucket_email: str = ""
    bitbucket_api_token: SecretStr | None = None
    # Jira project key -> Bitbucket repo slugs. A single string is accepted too.
    project_repo_map: dict[str, list[str]] = {}

    # The working branch (or commit) the code is read at. A request can override it; a repo can have
    # its own entry. Blank means each repo's default branch.
    code_branch: str = ""
    repo_branch_map: dict[str, str] = {}

    bitbucket_timeout_seconds: float = 15
    # Phase 3 (RCA) limits
    sample_repos_dir: Path = PROJECT_ROOT / "data" / "sample_repos"
    max_code_chars: int = 24000  # code excerpts in the first AI call
    max_code_total_chars: int = 40000  # all code sent over all calls
    max_code_file_bytes: int = 200_000  # larger files are skipped
    max_code_listing: int = 3000  # files listed per repo before the list is cut
    rca_max_rounds: int = 2  # exploration rounds before the final answer

    rca_api_url: str = "http://localhost:8000"

    # Term check (a separate feature): a read-only OpenSearch user searching report text.
    opensearch_url: str = ""
    opensearch_index: str = "finance_reports_lucene_v3"
    opensearch_user: str = ""
    opensearch_password: SecretStr | None = None
    opensearch_verify_certs: bool = True
    opensearch_ca_certs: Path | None = None  # only for a private certificate authority
    opensearch_timeout_seconds: float = 15
    opensearch_chunk_field: str = "chunk_index"  # the sortable chunk number field
    opensearch_max_snippets: int = Field(default=5, ge=1, le=50)  # snippets shown per term
    opensearch_max_chunks: int = Field(default=5000, ge=1)  # chunks read when joining a file

    # Jira answers (ticket lists, ticket + comments) are kept this long; 0 turns the cache off.
    ticket_cache_seconds: int = Field(default=300, ge=0)

    # gpt-4o-mini has a limited context window: cap what we send.
    max_description_chars: int = 6000
    max_comment_chars: int = 1500
    max_comments: int = 20
    max_evidence_chars: int = 8000  # per evidence item sent to the model
    max_evidence_total_chars: int = 24000  # all evidence sent in one review
    max_trace_chars: int = 30000  # the trace digest sent to the model
    max_trace_steps: int = 150  # steps listed per trace before the middle is cut

    @field_validator(
        "jira_projects",
        "jira_todo_statuses",
        "jira_in_progress_statuses",
        "jira_issue_types",
        mode="before",
    )
    @classmethod
    def _split_csv(cls, v: object) -> object:
        if isinstance(v, str):
            return [p.strip() for p in v.split(",") if p.strip()]
        return v

    @field_validator("code_branch")
    @classmethod
    def _strip_branch(cls, v: str) -> str:
        return v.strip()

    @field_validator("project_repo_map", mode="before")
    @classmethod
    def _repo_map_values_to_lists(cls, v: object) -> object:
        if isinstance(v, dict):
            return {k: [val] if isinstance(val, str) else val for k, val in v.items()}
        return v


@lru_cache
def get_settings() -> Settings:
    return Settings()
