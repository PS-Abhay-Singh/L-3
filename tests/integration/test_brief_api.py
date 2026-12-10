"""The brief endpoint (ticket-only and from code) and the code-branches endpoint."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rca_agent.agent.brief_engine import BriefCache
from rca_agent.agent.rca import RCAInputError
from rca_agent.agent.ticket_analyzer import TicketAnalyzer
from rca_agent.api.main import (
    app,
    get_analyzer,
    get_brief_cache,
    get_brief_engine,
    get_code_source,
    get_ticket_source,
)
from rca_agent.config import Settings, get_settings
from rca_agent.integrations.code_source import BranchInfo, CodeSourceError, LocalSampleCodeSource
from rca_agent.integrations.jira import SampleTicketSource
from rca_agent.llm import AnalysisError
from rca_agent.models import CodeBriefResponse

ROOT = Path(__file__).resolve().parents[2]
BRANCH = "backup/prod/from-2026-11-18"
BRIEF_URL = "/tickets/AI-101/brief"
BRANCHES_URL = "/tickets/AI-101/code-branches"


class BranchSource(LocalSampleCodeSource):
    """The sample repos, but with real-looking branches and per-repo failures."""

    def __init__(self, root: Path) -> None:
        super().__init__(root)
        self.listed: list[tuple[str, str, int]] = []
        self.broken: set[str] = set()

    def repos_for_project(self, project: str) -> list[str]:
        return ["ai-supervisor", "ai-gateway"]

    async def list_branches(self, repo: str, query: str, limit: int) -> list[BranchInfo]:
        self.listed.append((repo, query, limit))
        if repo in self.broken:
            raise CodeSourceError("Bitbucket refused the request (HTTP 403).")
        return [
            BranchInfo(BRANCH, "abc1234567890def", "2026-11-18T10:00:00"),
            BranchInfo("main", "", ""),
        ]

    async def resolve_ref(self, repo: str, branch: str) -> tuple[str, str | None]:
        if repo == "ai-gateway" and branch == BRANCH:
            raise CodeSourceError(f"Branch '{branch}' was not found in repository '{repo}'.")
        return branch, "abc1234567890def"


class FakeEngine:
    def __init__(self, outcome: Any) -> None:
        self.outcome = outcome
        self.requests: list[Any] = []

    async def generate(self, ticket: Any, request: Any) -> CodeBriefResponse:
        self.requests.append((ticket.key, request))
        if isinstance(self.outcome, Exception):
            raise self.outcome
        return self.outcome


def brief_response() -> CodeBriefResponse:
    return CodeBriefResponse(
        problem="p",
        expected_solution="e",
        known_facts=[],
        unknowns=[],
        evidence_needed=[],
        mode="code",
        refs=[f"ai-supervisor@{BRANCH}@abc1234"],
    )


@pytest.fixture
def source() -> BranchSource:
    return BranchSource(ROOT / "data" / "sample_repos")


@pytest.fixture
def client(dev_settings: Settings, source: BranchSource) -> Iterator[TestClient]:
    app.dependency_overrides[get_ticket_source] = lambda: SampleTicketSource(
        dev_settings.sample_tickets_dir
    )
    app.dependency_overrides[get_settings] = lambda: dev_settings
    app.dependency_overrides[get_code_source] = lambda: source
    # Never the real providers: a canned brief in dev mode, and a fake engine for code briefs.
    app.dependency_overrides[get_analyzer] = lambda: TicketAnalyzer(dev_settings)
    app.dependency_overrides[get_brief_engine] = lambda: FakeEngine(brief_response())
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def use_engine(engine: FakeEngine) -> None:
    app.dependency_overrides[get_brief_engine] = lambda: engine


# --- the brief endpoint --------------------------------------------------------------------


def test_no_body_is_the_ticket_only_brief_as_before(client: TestClient) -> None:
    data = client.post("/tickets/PAY-101/brief").json()
    assert data["mode"] == "ticket_only" and data["problem"] and data["evidence_needed"]
    assert data["refs"] == [] and data["code_facts"] == []


def test_use_code_false_is_also_ticket_only(client: TestClient) -> None:
    data = client.post("/tickets/PAY-101/brief", json={"use_code": False}).json()
    assert data["mode"] == "ticket_only"


def test_the_code_brief_passes_the_request_to_the_engine(client: TestClient) -> None:
    engine = FakeEngine(brief_response())
    use_engine(engine)
    sent = {"use_code": True, "allow_code_to_ai": True, "branch": BRANCH, "hints": "gate"}
    response = client.post(BRIEF_URL, json=sent)
    assert response.status_code == 200
    data = response.json()
    assert data["mode"] == "code" and data["refs"] == [f"ai-supervisor@{BRANCH}@abc1234"]
    key, request = engine.requests[0]
    assert key == "AI-101" and request.branch == BRANCH and request.hints == "gate"


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (RCAInputError("Tick the box first.", 400), 400),
        (RCAInputError("No repositories are mapped.", 422), 422),
        (CodeSourceError(f"Branch '{BRANCH}' was not found."), 502),
        (AnalysisError("No AI provider is configured."), 503),
    ],
)
def test_errors_map_to_clear_statuses(client: TestClient, error: Exception, status: int) -> None:
    use_engine(FakeEngine(error))
    response = client.post(BRIEF_URL, json={"use_code": True, "allow_code_to_ai": True})
    assert response.status_code == status and str(error) in response.json()["detail"]


def test_an_unknown_ticket_is_404_before_any_code_is_read(client: TestClient) -> None:
    engine = FakeEngine(brief_response())
    use_engine(engine)
    response = client.post("/tickets/NOPE-1/brief", json={"use_code": True})
    assert response.status_code == 404 and engine.requests == []


def test_a_branch_name_that_is_too_long_is_rejected(client: TestClient) -> None:
    response = client.post(BRIEF_URL, json={"use_code": True, "branch": "x" * 201})
    assert response.status_code == 422


def test_refreshing_also_forgets_remembered_code_briefs(client: TestClient) -> None:
    cache = BriefCache()
    cache.put("k", brief_response())
    app.dependency_overrides[get_brief_cache] = lambda: cache
    assert client.post("/cache/clear").status_code == 200
    assert cache.get("k") is None


# --- the branch picker ---------------------------------------------------------------------


def test_branches_are_listed_per_repo_with_the_default_from_settings(
    client: TestClient, source: BranchSource, dev_settings: Settings
) -> None:
    dev_settings.code_branch = BRANCH
    data = client.get(BRANCHES_URL, params={"q": "backup"}).json()
    assert data["default_branch"] == BRANCH and data["source"] == "sample"
    assert [r["repo"] for r in data["repos"]] == ["ai-supervisor", "ai-gateway"]
    assert data["repos"][0]["branches"][0] == {
        "name": BRANCH,
        "commit": "abc1234567890def",
        "date": "2026-11-18T10:00:00",
    }
    assert {(repo, query, limit) for repo, query, limit in source.listed} == {
        ("ai-supervisor", "backup", 50),
        ("ai-gateway", "backup", 50),
    }


def test_the_chosen_branch_shows_its_commit_and_which_repo_lacks_it(client: TestClient) -> None:
    data = client.get(BRANCHES_URL, params={"branch": BRANCH}).json()
    first, second = data["repos"]
    assert first["selected"]["commit"] == "abc1234567890def" and first["error"] == ""
    assert second["selected"] is None and second["error"] == ""  # no such branch there


def test_a_repo_that_cannot_be_listed_reports_why_without_failing_the_page(
    client: TestClient, source: BranchSource
) -> None:
    source.broken = {"ai-gateway"}
    data = client.get(BRANCHES_URL).json()
    assert data["repos"][0]["error"] == "" and "403" in data["repos"][1]["error"]
    assert data["repos"][1]["branches"] == []


def test_with_no_branch_chosen_nothing_is_selected(client: TestClient) -> None:
    data = client.get(BRANCHES_URL).json()
    assert all(repo["selected"] is None for repo in data["repos"])


def test_an_unknown_ticket_has_no_branch_list(client: TestClient) -> None:
    assert client.get("/tickets/NOPE-1/code-branches").status_code == 404
