from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from rca_agent.agent.evidence import EvidenceChecker
from rca_agent.agent.ticket_analyzer import TicketAnalyzer
from rca_agent.api.main import (
    app,
    get_analyzer,
    get_evidence_checker,
    get_ticket_source,
)
from rca_agent.config import Settings, get_settings
from rca_agent.integrations.jira import SampleTicketSource
from rca_agent.llm import ProviderChain, ProviderError
from rca_agent.models import ItemReview, LLMEvidenceReview, TicketBrief

ROOT = Path(__file__).resolve().parents[2]
BRIEF = json.loads((ROOT / "data/sample_tickets/PAY-101.brief.json").read_text(encoding="utf-8"))
PLAIN = (ROOT / "tests/fixtures/plain.log").read_text(encoding="utf-8")
ITEMS = [e["item"] for e in BRIEF["evidence_needed"]]


class FakeProvider:
    def __init__(self, name: str, result: Any) -> None:
        self.name = name
        self._result = result

    async def parse(self, messages: Any, schema: Any) -> Any:
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


def chain(primary: Any, secondary: Any) -> ProviderChain:
    return ProviderChain([FakeProvider("openai", primary), FakeProvider("nvidia", secondary)])


@pytest.fixture
def dev(dev_settings: Settings) -> Iterator[Settings]:
    app.dependency_overrides[get_settings] = lambda: dev_settings
    app.dependency_overrides[get_ticket_source] = lambda: SampleTicketSource(
        dev_settings.sample_tickets_dir
    )
    try:
        yield dev_settings
    finally:
        app.dependency_overrides.clear()


def test_health_lists_providers_in_order(dev: Settings) -> None:
    client = TestClient(app)
    both = dev.model_copy(
        update={"openai_api_key": SecretStr("sk-x"), "nvidia_api_key": SecretStr("nv-x")}
    )
    app.dependency_overrides[get_settings] = lambda: both
    data = client.get("/health").json()
    assert data["providers"] == ["openai", "nvidia"]
    assert data["fallback_configured"] is True
    assert data["openai_configured"] is True

    one = dev.model_copy(update={"nvidia_api_key": SecretStr("nv-x")})
    app.dependency_overrides[get_settings] = lambda: one
    data = client.get("/health").json()
    assert data["providers"] == ["nvidia"]
    assert data["fallback_configured"] is False
    assert data["openai_configured"] is False

    app.dependency_overrides[get_settings] = lambda: dev
    assert client.get("/health").json()["providers"] == []


def test_brief_response_includes_llm_info(dev: Settings) -> None:
    app.dependency_overrides[get_analyzer] = lambda: TicketAnalyzer(dev)
    data = TestClient(app).post("/tickets/PAY-101/brief").json()
    assert data["llm"]["provider"] == "canned"
    assert data["llm"]["fallback_used"] is False
    for field in ("problem", "expected_solution", "known_facts", "unknowns", "evidence_needed"):
        assert field in data


def test_brief_reports_fallback(dev: Settings) -> None:
    brief = TicketBrief.model_validate(BRIEF)
    analyzer = TicketAnalyzer(dev, chain=chain(ProviderError("rate limit"), brief))
    app.dependency_overrides[get_analyzer] = lambda: analyzer
    data = TestClient(app).post("/tickets/PAY-101/brief").json()
    assert data["llm"]["provider"] == "nvidia"
    assert data["llm"]["fallback_used"] is True
    assert data["llm"]["fallback_reason"] == "openai failed (rate limit)"


def test_evidence_check_reports_fallback(dev: Settings) -> None:
    review = LLMEvidenceReview(
        items=[
            ItemReview(checklist_item=n, status="ok", reason="fine", follow_ups=[]) for n in ITEMS
        ],
        overall_gaps=[],
    )
    checker = EvidenceChecker(dev, chain=chain(ProviderError("timeout"), review))
    app.dependency_overrides[get_evidence_checker] = lambda: checker
    body = {
        "brief": BRIEF,
        "evidence": [{"checklist_item": n, "content": PLAIN} for n in ITEMS],
    }
    data = TestClient(app).post("/tickets/PAY-101/evidence/check", json=body).json()
    assert data["ai_reviewed"] is True
    assert data["llm"]["provider"] == "nvidia" and data["llm"]["fallback_used"] is True


def test_all_providers_failed_returns_503_listing_attempts(dev: Settings) -> None:
    analyzer = TicketAnalyzer(
        dev, chain=chain(ProviderError("rate limit"), ProviderError("timeout"))
    )
    app.dependency_overrides[get_analyzer] = lambda: analyzer
    resp = TestClient(app).post("/tickets/PAY-101/brief")
    assert resp.status_code == 503
    assert "openai: rate limit; nvidia: timeout" in resp.text


class VisionProvider(FakeProvider):
    supports_vision = True

    async def read_image(self, image_b64: str, mime: str) -> str:
        return "Error 500 on /reports"


def test_screenshots_and_several_files_work_through_the_api(dev: Settings) -> None:
    import base64

    png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 20).decode()
    review = LLMEvidenceReview(
        items=[
            ItemReview(checklist_item=n, status="ok", reason="fine", follow_ups=[]) for n in ITEMS
        ],
        overall_gaps=[],
    )
    checker = EvidenceChecker(dev, chain=ProviderChain([VisionProvider("openai", review)]))
    app.dependency_overrides[get_evidence_checker] = lambda: checker
    parts = [
        {"name": "a.log", "content": PLAIN},
        {"name": "b.log", "content": PLAIN},
        {"name": "shot.png", "image_b64": png, "image_mime": "image/png"},
    ]
    body = {"brief": BRIEF, "evidence": [{"checklist_item": ITEMS[0], "parts": parts}]}
    resp = TestClient(app).post("/tickets/PAY-101/evidence/check", json=body)
    assert resp.status_code == 200
    data = resp.json()
    assert data["vision_llm"]["provider"] == "openai"
    assert "image" in data["items"][0]["detected_format"]

    bad = {
        **body,
        "evidence": [
            {
                "checklist_item": ITEMS[0],
                "parts": [{"name": "x.png", "image_b64": png, "image_mime": "image/gif"}],
            }
        ],
    }
    assert TestClient(app).post("/tickets/PAY-101/evidence/check", json=bad).status_code == 422
