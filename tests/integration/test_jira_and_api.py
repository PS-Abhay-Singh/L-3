from __future__ import annotations

import inspect
from typing import Any

import httpx
import pytest
import respx
from fastapi.testclient import TestClient

from rca_agent.agent.ticket_analyzer import TicketAnalyzer
from rca_agent.api.main import app, get_analyzer, get_ticket_source
from rca_agent.config import Settings
from rca_agent.integrations import jira
from rca_agent.integrations.jira import JiraClient, SampleTicketSource, TicketNotFoundError

BASE = "https://example.atlassian.net"

ISSUES = {
    "issues": [
        {
            "key": "PAY-7",
            "fields": {
                "summary": "Bug",
                "status": {"name": "To Do"},
                "project": {"key": "PAY"},
            },
        }
    ]
}


def adf(text: str) -> dict[str, Any]:
    return {
        "type": "doc",
        "version": 1,
        "content": [{"type": "paragraph", "content": [{"type": "text", "text": text}]}],
    }


@respx.mock
async def test_list_todo_tickets_builds_jql_and_maps_results(jira_settings: Settings) -> None:
    route = respx.get(f"{BASE}/rest/api/3/search/jql").mock(
        return_value=httpx.Response(200, json=ISSUES)
    )
    client = JiraClient(jira_settings)
    tickets = await client.list_todo_tickets()
    assert [t.key for t in tickets] == ["PAY-7"]
    jql = route.calls[0].request.url.params["jql"]
    assert 'project in ("PAY", "OPS")' in jql and 'status in ("To Do")' in jql
    assert "currentUser" not in jql and "issuetype" not in jql
    await client.aclose()


@respx.mock
async def test_only_my_bugs_filters_are_added_to_jql(jira_settings: Settings) -> None:
    settings = jira_settings.model_copy(
        update={"jira_only_my_tickets": True, "jira_issue_types": ["Bug"]}
    )
    route = respx.get(f"{BASE}/rest/api/3/search/jql").mock(
        return_value=httpx.Response(200, json=ISSUES)
    )
    client = JiraClient(settings)
    await client.list_todo_tickets()
    jql = route.calls[0].request.url.params["jql"]
    assert 'issuetype in ("Bug")' in jql
    assert "assignee = currentUser()" in jql
    assert jql.endswith("ORDER BY created DESC")
    await client.aclose()


@respx.mock
async def test_board_id_uses_agile_board_endpoint(jira_settings: Settings) -> None:
    settings = jira_settings.model_copy(update={"jira_board_id": 266})
    board = respx.get(f"{BASE}/rest/agile/1.0/board/266/issue").mock(
        return_value=httpx.Response(200, json=ISSUES)
    )
    plain = respx.get(f"{BASE}/rest/api/3/search/jql").mock(
        return_value=httpx.Response(200, json={"issues": []})
    )
    client = JiraClient(settings)
    tickets = await client.list_todo_tickets()
    assert [t.key for t in tickets] == ["PAY-7"]
    assert board.called and not plain.called
    assert 'status in ("To Do")' in board.calls[0].request.url.params["jql"]
    await client.aclose()


@respx.mock
async def test_get_ticket_converts_adf_and_loads_comments(jira_settings: Settings) -> None:
    respx.get(f"{BASE}/rest/api/3/issue/PAY-7").mock(
        return_value=httpx.Response(
            200,
            json={
                "key": "PAY-7",
                "fields": {
                    "summary": "Bug",
                    "description": adf("Checkout fails"),
                    "status": {"name": "To Do"},
                    "project": {"key": "PAY"},
                },
            },
        )
    )
    respx.get(f"{BASE}/rest/api/3/issue/PAY-7/comment").mock(
        return_value=httpx.Response(
            200,
            json={
                "comments": [
                    {
                        "author": {"displayName": "Ann"},
                        "created": "2026-11-01T00:00:00.000+0000",
                        "body": adf("Seen in prod"),
                    }
                ]
            },
        )
    )
    client = JiraClient(jira_settings)
    t = await client.get_ticket("PAY-7")
    assert t.description == "Checkout fails"
    assert t.comments[0].author == "Ann" and t.comments[0].body == "Seen in prod"
    assert t.url == f"{BASE}/browse/PAY-7"
    await client.aclose()


@respx.mock
async def test_missing_ticket_raises_not_found(jira_settings: Settings) -> None:
    respx.get(f"{BASE}/rest/api/3/issue/NOPE-1").mock(return_value=httpx.Response(404))
    client = JiraClient(jira_settings)
    with pytest.raises(TicketNotFoundError):
        await client.get_ticket("NOPE-1")
    await client.aclose()


@respx.mock
async def test_retries_on_503_then_succeeds(jira_settings: Settings) -> None:
    respx.get(f"{BASE}/rest/api/3/search/jql").mock(
        side_effect=[httpx.Response(503), httpx.Response(200, json={"issues": []})]
    )
    client = JiraClient(jira_settings)
    assert await client.list_todo_tickets() == []
    await client.aclose()


def test_jira_client_only_issues_get_requests() -> None:
    src = inspect.getsource(jira.JiraClient)
    for verb in (".post(", ".put(", ".delete(", ".patch("):
        assert verb not in src


def test_api_end_to_end_in_dev_mode(dev_settings: Settings) -> None:
    app.dependency_overrides[get_ticket_source] = lambda: SampleTicketSource(
        dev_settings.sample_tickets_dir
    )
    app.dependency_overrides[get_analyzer] = lambda: TicketAnalyzer(dev_settings)
    try:
        c = TestClient(app)
        listing = c.get("/tickets").json()
        assert {t["key"] for t in listing} == {"PAY-101", "AI-101"}
        assert c.get("/tickets/PAY-101").json()["comments"]
        brief = c.post("/tickets/PAY-101/brief").json()
        assert brief["problem"] and brief["evidence_needed"][0]["steps"]
        assert c.get("/tickets/NOPE-1").status_code == 404
    finally:
        app.dependency_overrides.clear()


# --- the "my In Progress tickets" list -------------------------------------------------------


@respx.mock
async def test_in_progress_list_asks_for_my_in_progress_tickets(jira_settings: Settings) -> None:
    route = respx.get(f"{BASE}/rest/api/3/search/jql").mock(
        return_value=httpx.Response(200, json=ISSUES)
    )
    client = JiraClient(jira_settings)
    tickets = await client.list_in_progress_tickets()
    assert [t.key for t in tickets] == ["PAY-7"]
    jql = route.calls[0].request.url.params["jql"]
    assert 'project in ("PAY", "OPS")' in jql and 'status in ("In Progress")' in jql
    assert "assignee = currentUser()" in jql  # "my" tickets, whatever JIRA_ONLY_MY_TICKETS says
    assert 'status in ("To Do")' not in jql
    await client.aclose()


@respx.mock
async def test_in_progress_statuses_are_configurable(jira_settings: Settings) -> None:
    custom = jira_settings.model_copy(update={"jira_in_progress_statuses": ["Doing", "In Review"]})
    route = respx.get(f"{BASE}/rest/api/3/search/jql").mock(
        return_value=httpx.Response(200, json={"issues": []})
    )
    client = JiraClient(custom)
    assert await client.list_in_progress_tickets() == []
    assert 'status in ("Doing", "In Review")' in route.calls[0].request.url.params["jql"]
    await client.aclose()


def test_the_in_progress_statuses_default_to_in_progress() -> None:
    assert Settings(_env_file=None).jira_in_progress_statuses == ["In Progress"]  # type: ignore[call-arg]


async def test_sample_source_lists_in_progress_tickets_apart_from_to_do(
    dev_settings: Settings,
) -> None:
    source = SampleTicketSource(dev_settings.sample_tickets_dir)
    assert [t.key for t in await source.list_in_progress_tickets()] == ["AI-102"]
    assert "AI-102" not in {t.key for t in await source.list_todo_tickets()}


def test_the_api_lists_in_progress_tickets_and_the_route_is_not_a_ticket_key(
    dev_settings: Settings,
) -> None:
    app.dependency_overrides[get_ticket_source] = lambda: SampleTicketSource(
        dev_settings.sample_tickets_dir
    )
    try:
        c = TestClient(app)
        response = c.get("/tickets/in-progress")
        assert response.status_code == 200
        assert [(t["key"], t["status"]) for t in response.json()] == [("AI-102", "In Progress")]
        assert c.get("/tickets/AI-102").json()["comments"]  # it opens like any other ticket
    finally:
        app.dependency_overrides.clear()
