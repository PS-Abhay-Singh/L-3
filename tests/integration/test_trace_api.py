from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rca_agent.agent.trace_analysis import TraceAnalyzer
from rca_agent.api.main import app, get_ticket_source, get_trace_analyzer
from rca_agent.config import Settings
from rca_agent.integrations.jira import SampleTicketSource
from rca_agent.llm import ProviderChain, ProviderError
from rca_agent.models import LLMChatReply, LLMTraceAnalysis, Suspect

ROOT = Path(__file__).resolve().parents[2]
RAW = (ROOT / "tests/fixtures/langfuse_pipeline.json").read_text(encoding="utf-8")
SUSPECT = Suspect(
    stage="company resolution",
    observation_ids=["aaaaaaaaaaaaaaa2"],
    evidence=["entity_resolution_candidate_ids repeat"],
    why="ids repeat",
    confidence="medium",
    check_next=["Open gate.company_resolution"],
)
ANALYSIS = LLMTraceAnalysis(summary="s", suspects=[SUSPECT], ready_for_phase3=True, missing_info=[])
CHAT = LLMChatReply(reply="ok", suspects=[SUSPECT], ready_for_phase3=True, questions=["q?"])
URL = "/tickets/PAY-101/trace-analysis"
CHAT_URL = "/tickets/PAY-101/trace-chat"


class FakeProvider:
    supports_vision = False

    def __init__(self, name: str, result: Any) -> None:
        self.name = name
        self._result = result

    async def parse(self, messages: Any, schema: Any) -> Any:
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


@pytest.fixture
def client(dev_settings: Settings) -> Iterator[TestClient]:
    app.dependency_overrides[get_ticket_source] = lambda: SampleTicketSource(
        dev_settings.sample_tickets_dir
    )
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def use(settings: Settings, *providers: FakeProvider) -> None:
    analyzer = TraceAnalyzer(settings, chain=ProviderChain(list(providers)))
    app.dependency_overrides[get_trace_analyzer] = lambda: analyzer


def body(**kw: Any) -> dict[str, Any]:
    return {"traces": [{"name": "t.json", "content": RAW}], "context": "stage 12302", **kw}


def test_analysis_then_chat_round_trip(client: TestClient, dev_settings: Settings) -> None:
    use(dev_settings, FakeProvider("openai", ANALYSIS))
    first = client.post(URL, json=body())
    assert first.status_code == 200
    data = first.json()
    assert data["suspects"][0]["observation_ids"] == ["aaaaaaaaaaaaaaa2"]
    assert data["ready_for_phase3"] is True and data["llm"]["provider"] == "openai"
    assert "retrieve_chunks" in data["digest"] and data["traces"][0]["steps"] == 9

    use(dev_settings, FakeProvider("openai", CHAT))
    chat = client.post(
        CHAT_URL,
        json={
            "digest": data["digest"],
            "summary": data["summary"],
            "suspects": data["suspects"],
            "context": "stage 12302",
            "history": [{"role": "user", "content": "hi"}],
            "message": "Is it the planner?",
        },
    )
    assert chat.status_code == 200
    reply = chat.json()
    assert reply["reply"] == "ok" and reply["questions"] == ["q?"]
    assert reply["llm"]["fallback_used"] is False


def test_fallback_is_reported_on_the_analysis(client: TestClient, dev_settings: Settings) -> None:
    use(
        dev_settings,
        FakeProvider("openai", ProviderError("timeout")),
        FakeProvider("nvidia", ANALYSIS),
    )
    llm = client.post(URL, json=body()).json()["llm"]
    assert llm["provider"] == "nvidia" and llm["fallback_reason"] == "openai failed (timeout)"


def test_errors(client: TestClient, dev_settings: Settings) -> None:
    use(dev_settings, FakeProvider("openai", ANALYSIS))
    assert client.post("/tickets/NOPE-1/trace-analysis", json=body()).status_code == 404
    assert client.post(URL, json={"traces": []}).status_code == 422
    assert client.post(CHAT_URL, json={"digest": "d", "message": ""}).status_code == 422

    use(
        dev_settings,
        FakeProvider("openai", ProviderError("rate limit")),
        FakeProvider("nvidia", ProviderError("timeout")),
    )
    resp = client.post(URL, json=body())
    assert resp.status_code == 503 and "openai: rate limit; nvidia: timeout" in resp.text

    app.dependency_overrides[get_trace_analyzer] = lambda: TraceAnalyzer(dev_settings)
    assert client.post(URL, json=body()).status_code == 503  # no provider configured
