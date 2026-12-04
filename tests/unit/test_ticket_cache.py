"""The Jira cache: the same ticket or list is fetched from Jira once per TTL window."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from rca_agent.api.main import app, get_ticket_source
from rca_agent.config import Settings
from rca_agent.integrations.jira import (
    CachedTicketSource,
    JiraClient,
    SampleTicketSource,
    TicketNotFoundError,
    build_ticket_source,
)
from rca_agent.models import Comment, Ticket, TicketSummary


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


class Counting:
    """A ticket source that counts how often Jira would have been asked."""

    def __init__(self) -> None:
        self.calls: list[str] = []
        self.closed = False
        self.fail = False

    async def list_todo_tickets(self) -> list[TicketSummary]:
        self.calls.append("todo")
        return [TicketSummary(key="A-1", title="t", status="To Do", project="A")]

    async def list_in_progress_tickets(self) -> list[TicketSummary]:
        self.calls.append("progress")
        return []

    async def get_ticket(self, key: str) -> Ticket:
        self.calls.append(f"get {key}")
        if self.fail:
            raise TicketNotFoundError(key)
        return Ticket(
            key=key,
            title="t",
            description="d",
            comments=[Comment(author="a", created="now", body="c")],
        )

    async def aclose(self) -> None:
        self.closed = True


def cached(ttl: float = 300, **kw: int) -> tuple[CachedTicketSource, Counting, Clock]:
    inner, clock = Counting(), Clock()
    return CachedTicketSource(inner, ttl_seconds=ttl, clock=clock, **kw), inner, clock


async def test_a_ticket_is_fetched_once_inside_the_window() -> None:
    source, inner, _ = cached()
    first = await source.get_ticket("A-1")
    second = await source.get_ticket("A-1")
    assert first == second and inner.calls == ["get A-1"]


async def test_each_ticket_and_each_list_has_its_own_entry() -> None:
    source, inner, _ = cached()
    await source.get_ticket("A-1")
    await source.get_ticket("A-2")
    await source.list_todo_tickets()
    await source.list_in_progress_tickets()
    await source.list_todo_tickets()
    await source.list_in_progress_tickets()
    assert inner.calls == ["get A-1", "get A-2", "todo", "progress"]


async def test_an_entry_expires_after_the_ttl() -> None:
    source, inner, clock = cached(ttl=60)
    await source.get_ticket("A-1")
    clock.now += 59
    await source.get_ticket("A-1")
    clock.now += 2
    await source.get_ticket("A-1")
    assert inner.calls == ["get A-1", "get A-1"]


async def test_a_ttl_of_zero_turns_the_cache_off() -> None:
    source, inner, _ = cached(ttl=0)
    await source.get_ticket("A-1")
    await source.get_ticket("A-1")
    assert inner.calls == ["get A-1", "get A-1"]


async def test_errors_are_never_cached() -> None:
    source, inner, _ = cached()
    inner.fail = True
    for _ in range(2):
        with pytest.raises(TicketNotFoundError):
            await source.get_ticket("A-1")
    inner.fail = False
    assert (await source.get_ticket("A-1")).key == "A-1"
    assert inner.calls == ["get A-1"] * 3


async def test_a_caller_changing_its_copy_does_not_change_the_cache() -> None:
    source, _, _ = cached()
    ticket = await source.get_ticket("A-1")
    ticket.description = "changed"
    ticket.comments.clear()
    again = await source.get_ticket("A-1")
    assert again.description == "d" and len(again.comments) == 1
    listing = await source.list_todo_tickets()
    listing.clear()
    assert len(await source.list_todo_tickets()) == 1


async def test_clear_forces_a_fresh_fetch() -> None:
    source, inner, _ = cached()
    await source.get_ticket("A-1")
    await source.list_todo_tickets()
    source.clear()
    await source.get_ticket("A-1")
    await source.list_todo_tickets()
    assert inner.calls == ["get A-1", "todo", "get A-1", "todo"]


async def test_the_cache_is_bounded() -> None:
    source, inner, _ = cached(max_tickets=2)
    for key in ("A-1", "A-2", "A-3"):
        await source.get_ticket(key)
    await source.get_ticket("A-3")  # still cached
    await source.get_ticket("A-1")  # the oldest was dropped
    assert inner.calls == ["get A-1", "get A-2", "get A-3", "get A-1"]


async def test_close_reaches_the_real_source() -> None:
    source, inner, _ = cached()
    await source.aclose()
    assert inner.closed


def test_only_the_jira_source_is_wrapped(dev_settings: Settings, jira_settings: Settings) -> None:
    assert isinstance(build_ticket_source(dev_settings), SampleTicketSource)  # files are free
    built = build_ticket_source(jira_settings)
    assert isinstance(built, CachedTicketSource)
    off = build_ticket_source(jira_settings.model_copy(update={"ticket_cache_seconds": 0}))
    assert isinstance(off, JiraClient)


def test_the_default_ttl_is_five_minutes_and_negative_is_rejected() -> None:
    assert Settings(_env_file=None).ticket_cache_seconds == 300  # type: ignore[call-arg]
    with pytest.raises(ValueError):
        Settings(_env_file=None, ticket_cache_seconds=-1)  # type: ignore[call-arg]


def test_the_api_can_clear_the_cache(dev_settings: Settings) -> None:
    source, inner, _ = cached()
    app.dependency_overrides[get_ticket_source] = lambda: source
    try:
        client = TestClient(app)
        client.get("/tickets/A-1")
        client.get("/tickets/A-1")
        assert inner.calls == ["get A-1"]
        assert client.post("/cache/clear").json() == {"cleared": True}
        client.get("/tickets/A-1")
        assert inner.calls == ["get A-1", "get A-1"]
    finally:
        app.dependency_overrides.clear()


def test_clearing_is_fine_when_the_source_has_no_cache(dev_settings: Settings) -> None:
    app.dependency_overrides[get_ticket_source] = lambda: SampleTicketSource(
        dev_settings.sample_tickets_dir
    )
    try:
        assert TestClient(app).post("/cache/clear").json() == {"cleared": False}
    finally:
        app.dependency_overrides.clear()
