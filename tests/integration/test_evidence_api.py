from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from rca_agent.agent.evidence import EvidenceChecker
from rca_agent.agent.ticket_analyzer import AnalysisError
from rca_agent.api.main import app, get_evidence_checker, get_ticket_source
from rca_agent.config import Settings
from rca_agent.integrations.jira import SampleTicketSource

ROOT = Path(__file__).resolve().parents[2]
BRIEF = json.loads((ROOT / "data/sample_tickets/PAY-101.brief.json").read_text(encoding="utf-8"))
PLAIN = (ROOT / "tests/fixtures/plain.log").read_text(encoding="utf-8")
ITEMS = [e["item"] for e in BRIEF["evidence_needed"]]
URL = "/tickets/PAY-101/evidence/check"


def payload(**overrides: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "brief": BRIEF,
        "evidence": [{"checklist_item": name, "content": PLAIN} for name in ITEMS],
    }
    body.update(overrides)
    return body


@pytest.fixture
def client(dev_settings: Settings) -> Iterator[TestClient]:
    app.dependency_overrides[get_ticket_source] = lambda: SampleTicketSource(
        dev_settings.sample_tickets_dir
    )
    app.dependency_overrides[get_evidence_checker] = lambda: EvidenceChecker(dev_settings)
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def test_check_evidence_end_to_end_dev_mode(client: TestClient) -> None:
    resp = client.post(URL, json=payload())
    assert resp.status_code == 200
    data = resp.json()
    assert [i["checklist_item"] for i in data["items"]] == ITEMS
    assert data["ai_reviewed"] is False
    assert data["ready_for_rca"] is True


def test_missing_items_make_it_not_ready(client: TestClient) -> None:
    data = client.post(URL, json=payload(evidence=[])).json()
    assert data["ready_for_rca"] is False
    assert {i["status"] for i in data["items"]} == {"missing"}


def test_unknown_ticket_returns_404(client: TestClient) -> None:
    assert client.post("/tickets/NOPE-1/evidence/check", json=payload()).status_code == 404


def test_invalid_window_returns_422(client: TestClient) -> None:
    body = payload(window_start="2026-12-02T00:00:00Z", window_end="2026-12-01T00:00:00Z")
    assert client.post(URL, json=body).status_code == 422


def test_unknown_checklist_item_returns_422(client: TestClient) -> None:
    body = payload(evidence=[{"checklist_item": "Not on the list", "content": PLAIN}])
    assert client.post(URL, json=body).status_code == 422


def test_oversized_content_returns_422(client: TestClient) -> None:
    body = payload(evidence=[{"checklist_item": ITEMS[0], "content": "x" * 5_000_000}])
    assert client.post(URL, json=body).status_code == 422


def test_analysis_error_returns_503(client: TestClient) -> None:
    class Failing:
        async def check(self, *_: Any) -> Any:
            raise AnalysisError("OPENAI_API_KEY is not set")

    app.dependency_overrides[get_evidence_checker] = lambda: Failing()
    resp = client.post(URL, json=payload())
    assert resp.status_code == 503 and "OPENAI_API_KEY" in resp.text


def test_odd_but_valid_evidence_does_not_crash(client: TestClient) -> None:
    weird = '[{"@timestamp": 99999999999999999, "@message": "ERROR boom in the payments service"}]'
    body = payload(evidence=[{"checklist_item": ITEMS[0], "content": weird}])
    assert client.post(URL, json=body).status_code == 200
