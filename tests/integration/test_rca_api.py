from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rca_agent.agent.rca import RCAEngine
from rca_agent.api.main import (
    app,
    get_code_source,
    get_rca_engine,
    get_ticket_source,
)
from rca_agent.config import Settings, get_settings
from rca_agent.integrations.code_source import CodeSourceError, LocalSampleCodeSource
from rca_agent.integrations.jira import SampleTicketSource
from rca_agent.llm import ProviderChain, ProviderError
from rca_agent.models import (
    LLMRCA,
    CodeCitation,
    ConfirmedCulprit,
    Hypothesis,
    LLMCodeStep,
    RCARequest,
)

ROOT = Path(__file__).resolve().parents[2]
SAMPLE_REPOS = ROOT / "data" / "sample_repos"
DIGEST = (ROOT / "tests/fixtures/langfuse_pipeline.json").read_text(encoding="utf-8")
CULPRIT = ConfirmedCulprit(
    stage="company resolution",
    observation_ids=["aaaaaaaaaaaaaaa2"],
    why="ids repeat",
    confidence="medium",
    check_next=[],
    session_ids=["s1"],
    engineer_notes=[],
)
URL = "/tickets/AI-101/rca"


def body(**overrides: Any) -> dict[str, Any]:
    request = RCARequest(
        culprit=CULPRIT, digest="entity_resolution_candidate_ids: [10417]", allow_code_to_ai=True
    )
    return {**request.model_dump(mode="json"), **overrides}


class Scripted:
    supports_vision = False

    def __init__(self, name: str, script: list[Any]) -> None:
        self.name = name
        self.script = list(script)

    async def parse(self, messages: Any, schema: Any) -> Any:
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def answer() -> LLMRCA:
    lines = (
        (SAMPLE_REPOS / "ai-supervisor/supervisor/gates/company_resolution.py")
        .read_text(encoding="utf-8")
        .splitlines()
    )
    n = next(i for i, line in enumerate(lines, 1) if "parent_id" in line)
    return LLMRCA(
        summary="The gate merged companies.",
        root_cause="candidate_ids reads parent_id.",
        hypotheses=[
            Hypothesis(
                title="parent id",
                explanation="e",
                confidence="high",
                trace_evidence=["entity_resolution_candidate_ids"],
                code=[
                    CodeCitation(
                        repo="ai-supervisor",
                        path="supervisor/gates/company_resolution.py",
                        start_line=n,
                        end_line=n,
                        quote="parent_id",
                    )
                ],
                commits=[],
            )
        ],
        suggested_fix="Use the company's own id.",
        not_proven=[],
        next_checks=[],
    )


@pytest.fixture
def client(dev_settings: Settings) -> Iterator[TestClient]:
    app.dependency_overrides[get_ticket_source] = lambda: SampleTicketSource(
        dev_settings.sample_tickets_dir
    )
    app.dependency_overrides[get_settings] = lambda: dev_settings
    app.dependency_overrides[get_code_source] = lambda: LocalSampleCodeSource(SAMPLE_REPOS)
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def use(settings: Settings, *providers: Scripted, source: Any = None) -> None:
    engine = RCAEngine(
        settings,
        source=source or LocalSampleCodeSource(SAMPLE_REPOS),
        chain=ProviderChain(list(providers)),
    )
    app.dependency_overrides[get_rca_engine] = lambda: engine


def test_rca_round_trip(client: TestClient, dev_settings: Settings) -> None:
    use(dev_settings, Scripted("openai", [LLMCodeStep(enough=True, actions=[]), answer()]))
    response = client.post(URL, json=body())
    assert response.status_code == 200
    data = response.json()
    assert data["confidence"] == "high" and data["root_cause"] == "candidate_ids reads parent_id."
    assert data["files_read"][0]["path"] == "supervisor/gates/company_resolution.py"
    assert data["markdown"].startswith("# Root cause analysis")
    assert [i["provider"] for i in data["llm"]] == ["openai", "openai"]


def test_the_fallback_is_reported(client: TestClient, dev_settings: Settings) -> None:
    down = Scripted("openai", [ProviderError("rate limit"), ProviderError("rate limit")])
    backup = Scripted("nvidia", [LLMCodeStep(enough=True, actions=[]), answer()])
    use(dev_settings, down, backup)
    data = client.post(URL, json=body()).json()
    assert all(i["provider"] == "nvidia" and i["fallback_used"] for i in data["llm"])


def test_missing_consent_is_a_400_and_nothing_runs(
    client: TestClient, dev_settings: Settings
) -> None:
    provider = Scripted("openai", [])
    use(dev_settings, provider)
    response = client.post(URL, json=body(allow_code_to_ai=False))
    assert response.status_code == 400 and "Tick the box" in response.json()["detail"]


def test_a_project_without_repos_is_a_422(client: TestClient, dev_settings: Settings) -> None:
    use(dev_settings, Scripted("openai", []))
    response = client.post("/tickets/PAY-101/rca", json=body())
    assert response.status_code == 422 and "PROJECT_REPO_MAP" in response.json()["detail"]


def test_a_bitbucket_error_is_a_502_with_the_hint(
    client: TestClient, dev_settings: Settings
) -> None:
    class Denied(LocalSampleCodeSource):
        async def list_files(self, repo: str, ref: str) -> tuple[list[str], bool]:
            raise CodeSourceError("Bitbucket denied access: needs read:repository")

    use(dev_settings, Scripted("openai", []), source=Denied(SAMPLE_REPOS))
    response = client.post(URL, json=body())
    assert response.status_code == 502 and "read:repository" in response.json()["detail"]


def test_no_provider_is_a_503(client: TestClient, dev_settings: Settings) -> None:
    use(dev_settings)
    response = client.post(URL, json=body())
    assert response.status_code == 503 and "OPENAI_API_KEY" in response.json()["detail"]


def test_all_providers_failing_is_a_503_listing_each(
    client: TestClient, dev_settings: Settings
) -> None:
    use(dev_settings, Scripted("openai", [ProviderError("timeout")]))
    response = client.post(URL, json=body())
    assert response.status_code == 503 and "openai: timeout" in response.json()["detail"]


def test_unknown_ticket_and_bad_body(client: TestClient, dev_settings: Settings) -> None:
    use(dev_settings, Scripted("openai", []))
    assert client.post("/tickets/NOPE-1/rca", json=body()).status_code == 404
    assert client.post(URL, json={"digest": "x"}).status_code == 422
    assert client.post(URL, json=body(hints="x" * 2001)).status_code == 422


def test_code_repos_names_the_source_repos_and_providers(
    client: TestClient, dev_settings: Settings
) -> None:
    settings = dev_settings.model_copy(update={"openai_api_key": "k", "nvidia_api_key": "k"})
    app.dependency_overrides[get_settings] = lambda: settings
    data = client.get("/tickets/AI-101/code-repos").json()
    assert data == {
        "source": "sample",
        "repos": ["ai-supervisor"],
        "providers": ["openai", "nvidia"],
    }
    assert client.get("/tickets/PAY-101/code-repos").json()["repos"] == []
    assert client.get("/tickets/NOPE-1/code-repos").status_code == 404


def test_health_shows_the_code_source_and_never_the_token(
    client: TestClient, dev_settings: Settings
) -> None:
    assert client.get("/health").json()["code_source"] == "sample"
    live = dev_settings.model_copy(
        update={
            "dev_mode": False,
            "bitbucket_workspace": "ws",
            "bitbucket_email": "me@example.com",
            "bitbucket_api_token": "tok-secret-123",
        }
    )
    app.dependency_overrides[get_settings] = lambda: live
    response = client.get("/health")
    assert response.json()["code_source"] == "bitbucket"
    assert "tok-secret-123" not in response.text
    none = dev_settings.model_copy(update={"dev_mode": False})
    app.dependency_overrides[get_settings] = lambda: none
    assert client.get("/health").json()["code_source"] is None
