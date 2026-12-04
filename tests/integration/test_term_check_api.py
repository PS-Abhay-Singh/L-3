"""POST /term-check and GET /term-check/status."""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from rca_agent.api.main import app
from rca_agent.api.term_check import get_term_client
from rca_agent.config import Settings, get_settings
from rca_agent.term_check.client import HL_CLOSE, HL_OPEN, Chunk, RawHit, TermCheckError

BASE = "https://os.example.com:9200"
URL = f"{BASE}/finance_reports_lucene_v3/_search"
PASSWORD = "s3cret-pw"
BODY = {"file_name": "70241.pdf", "terms": ["senior notes"]}


def settings(**extra: Any) -> Settings:
    values: dict[str, Any] = {
        "opensearch_url": BASE,
        "opensearch_user": "reader",
        "opensearch_password": PASSWORD,
    }
    values.update(extra)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


class Fake:
    def __init__(self, error: TermCheckError | None = None) -> None:
        self.error = error
        self.closed = False

    async def find_files(self, name: str) -> list[str]:
        if self.error:
            raise self.error
        return ["70241.pdf"] if name.startswith("70241") else []

    async def phrase_search(self, file_name: str, phrases: list[str]) -> tuple[int, list[RawHit]]:
        return 1, [RawHit(chunk=3, snippet=f"the {HL_OPEN}{phrases[0]}{HL_CLOSE} are due")]

    async def iter_chunks(self, file_name: str) -> tuple[list[Chunk], bool]:
        return [], False


@pytest.fixture
def client() -> Iterator[TestClient]:
    app.dependency_overrides[get_settings] = lambda: settings()
    try:
        yield TestClient(app)
    finally:
        app.dependency_overrides.clear()


def use(fake: Fake) -> None:
    app.dependency_overrides[get_term_client] = lambda: fake


def test_a_check_round_trips(client: TestClient) -> None:
    use(Fake())
    response = client.post("/term-check", json=BODY)
    assert response.status_code == 200
    data = response.json()
    assert data["file_found"] is True and data["matched_file"] == "70241.pdf"
    term = data["terms"][0]
    assert term["found"] is True and term["matches"][0]["chunks"] == [3]
    assert term["matches"][0]["snippet"] == "the **senior notes** are due"


def test_a_missing_file_is_a_normal_answer_not_an_error(client: TestClient) -> None:
    use(Fake())
    response = client.post("/term-check", json={**BODY, "file_name": "nope.pdf"})
    assert response.status_code == 200 and response.json()["file_found"] is False


@pytest.mark.parametrize(
    ("kind", "status", "text"),
    [
        ("not_configured", 503, "OPENSEARCH_URL"),
        ("auth", 502, "rejected the login"),
        ("unreachable", 502, "Cannot reach"),
        ("timeout", 502, "too long"),
        ("server", 502, "HTTP 500"),
    ],
)
def test_each_failure_has_its_own_status_and_message(
    client: TestClient, kind: str, status: int, text: str
) -> None:
    messages = {
        "not_configured": "Set OPENSEARCH_URL, OPENSEARCH_USER and OPENSEARCH_PASSWORD in .env.",
        "auth": "OpenSearch rejected the login: check OPENSEARCH_USER.",
        "unreachable": "Cannot reach OpenSearch (ConnectError).",
        "timeout": "OpenSearch took too long to answer (over 15 s).",
        "server": "OpenSearch returned HTTP 500.",
    }
    use(Fake(TermCheckError(kind, messages[kind])))  # type: ignore[arg-type]
    response = client.post("/term-check", json=BODY)
    assert response.status_code == status and text in response.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {"file_name": "", "terms": ["a"]},
        {"file_name": "a/b.pdf", "terms": ["a"]},
        {"file_name": "a.pdf", "terms": []},
        {"file_name": "a.pdf", "terms": ["x" * 201]},
        {"file_name": "a.pdf", "terms": [f"t{i}" for i in range(21)]},
        {"file_name": "a.pdf"},
    ],
)
def test_bad_input_is_a_422(client: TestClient, body: dict[str, Any]) -> None:
    use(Fake())
    assert client.post("/term-check", json=body).status_code == 422


def test_status_says_whether_it_is_configured(client: TestClient) -> None:
    assert client.get("/term-check/status").json() == {
        "configured": True,
        "index": "finance_reports_lucene_v3",
    }
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)  # type: ignore[call-arg]
    assert client.get("/term-check/status").json()["configured"] is False


def test_without_settings_the_check_is_a_503_and_never_reaches_out() -> None:
    app.dependency_overrides[get_settings] = lambda: Settings(_env_file=None)  # type: ignore[call-arg]
    try:
        response = TestClient(app).post("/term-check", json=BODY)
    finally:
        app.dependency_overrides.clear()
    assert response.status_code == 503 and "OPENSEARCH_URL" in response.json()["detail"]


@respx.mock
def test_end_to_end_through_the_real_client_and_a_rejected_login(client: TestClient) -> None:
    respx.post(URL).mock(return_value=httpx.Response(401, text="bad credentials"))
    response = client.post("/term-check", json=BODY)
    assert response.status_code == 502 and "rejected the login" in response.json()["detail"]
    assert PASSWORD not in response.text


@respx.mock
def test_end_to_end_through_the_real_client_finds_a_term(client: TestClient) -> None:
    files = {"aggregations": {"files": {"buckets": [{"key": "70241.pdf", "doc_count": 4}]}}}
    found = {
        "hits": {
            "total": {"value": 1},
            "hits": [
                {
                    "_source": {"chunk_index": 5, "file_name": "70241.pdf"},
                    "highlight": {"content": [f"the {HL_OPEN}senior notes{HL_CLOSE}"]},
                }
            ],
        }
    }
    respx.post(URL).mock(
        side_effect=[httpx.Response(200, json=files), httpx.Response(200, json=found)]
    )
    data = client.post("/term-check", json=BODY).json()
    assert data["terms"][0]["found"] is True and data["terms"][0]["matches"][0]["chunks"] == [5]


def test_the_ticket_api_is_unchanged(client: TestClient) -> None:
    assert client.get("/health").status_code == 200
    paths = set(client.get("/openapi.json").json()["paths"])
    assert {"/tickets", "/tickets/{key}", "/term-check", "/term-check/status"} <= paths
