"""Read-only Jira Cloud client plus a file-backed source for dev mode.

Only GET requests are ever issued. The API token needs no write scopes.
"""

from __future__ import annotations

import json
import time
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any, Protocol

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from rca_agent.config import Settings
from rca_agent.models import Comment, Ticket, TicketSummary


class TicketNotFoundError(Exception):
    pass


class TicketSource(Protocol):
    async def list_todo_tickets(self) -> list[TicketSummary]: ...
    async def list_in_progress_tickets(self) -> list[TicketSummary]: ...
    async def get_ticket(self, key: str) -> Ticket: ...


# --- ADF (Atlassian Document Format) -> plain text -------------------------------------

_BLOCKS = {"paragraph", "heading", "blockquote", "panel", "mediaSingle"}


def adf_to_text(node: Any) -> str:
    """Convert an ADF document (or a plain string) into readable plain text."""
    if node is None:
        return ""
    if isinstance(node, str):
        return node
    return _render(node).strip()


def _render(node: dict[str, Any]) -> str:
    t = node.get("type")
    attrs = node.get("attrs") or {}
    children = node.get("content") or []

    if t == "text":
        return str(node.get("text", ""))
    if t == "hardBreak":
        return "\n"
    if t == "rule":
        return "\n---\n"
    if t == "mention":
        return str(attrs.get("text") or "@user")
    if t == "emoji":
        return str(attrs.get("text") or attrs.get("shortName") or "")
    if t in {"inlineCard", "blockCard"}:
        return str(attrs.get("url") or "")
    if t in {"media", "mediaInline"}:
        return "[attachment]"
    if t == "codeBlock":
        body = "".join(_render(c) for c in children)
        return f"\n```\n{body}\n```\n"
    if t in {"bulletList", "orderedList"}:
        lines = []
        for i, item in enumerate(children, start=1):
            marker = f"{i}. " if t == "orderedList" else "- "
            inner = "".join(_render(c) for c in item.get("content", [])).strip()
            lines.append(marker + inner.replace("\n", "\n  "))
        return "\n" + "\n".join(lines) + "\n"
    if t == "table":
        rows = []
        for row in children:
            cells = [
                "".join(_render(c) for c in cell.get("content", [])).strip().replace("\n", " ")
                for cell in row.get("content", [])
            ]
            rows.append(" | ".join(cells))
        return "\n" + "\n".join(rows) + "\n"

    inner = "".join(_render(c) for c in children)
    if t in _BLOCKS:
        return f"\n{inner}\n"
    return inner


# --- Live Jira Cloud client -------------------------------------------------------------


def _retryable(exc: BaseException) -> bool:
    if isinstance(exc, httpx.TransportError):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in {429, 500, 502, 503, 504}
    return False


def _quote(values: list[str]) -> str:
    return ", ".join('"' + v.replace('"', '\\"') + '"' for v in values)


class JiraClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        if not (settings.jira_base_url and settings.jira_email and settings.jira_api_token):
            raise ValueError("JIRA_BASE_URL, JIRA_EMAIL and JIRA_API_TOKEN must be set")
        self._base = settings.jira_base_url.rstrip("/")
        self._projects = settings.jira_projects
        self._statuses = settings.jira_todo_statuses
        self._in_progress_statuses = settings.jira_in_progress_statuses
        self._issue_types = settings.jira_issue_types
        self._only_mine = settings.jira_only_my_tickets
        self._board_id = settings.jira_board_id
        self._client = client or httpx.AsyncClient(
            base_url=self._base,
            auth=(settings.jira_email, settings.jira_api_token.get_secret_value()),
            headers={"Accept": "application/json"},
            timeout=20.0,
        )

    @retry(
        retry=retry_if_exception(_retryable),
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=0.5, max=5),
        reraise=True,
    )
    async def _get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = await self._client.get(path, params=params)
        resp.raise_for_status()
        data: dict[str, Any] = resp.json()
        return data

    @staticmethod
    def build_jql(
        projects: list[str],
        statuses: list[str],
        issue_types: list[str] | None = None,
        only_mine: bool = False,
    ) -> str:
        clauses = []
        if projects:
            clauses.append(f"project in ({_quote(projects)})")
        if statuses:
            clauses.append(f"status in ({_quote(statuses)})")
        if issue_types:
            clauses.append(f"issuetype in ({_quote(issue_types)})")
        if only_mine:
            clauses.append("assignee = currentUser()")
        where = " AND ".join(clauses)
        return f"{where} ORDER BY created DESC".strip()

    async def list_todo_tickets(self) -> list[TicketSummary]:
        return await self._search(self._statuses, self._only_mine)

    async def list_in_progress_tickets(self) -> list[TicketSummary]:
        # "My" tickets: always the token owner's, whatever JIRA_ONLY_MY_TICKETS says.
        return await self._search(self._in_progress_statuses, True)

    async def _search(self, statuses: list[str], only_mine: bool) -> list[TicketSummary]:
        params: dict[str, Any] = {
            "jql": self.build_jql(self._projects, statuses, self._issue_types, only_mine),
            "fields": "summary,status,project",
            "maxResults": 50,
        }
        if self._board_id is not None:
            # Issues on that board that also match the JQL above.
            path = f"/rest/agile/1.0/board/{self._board_id}/issue"
        else:
            path = "/rest/api/3/search/jql"
        data = await self._get(path, params)
        return [
            TicketSummary(
                key=i["key"],
                title=i["fields"].get("summary", ""),
                status=(i["fields"].get("status") or {}).get("name", ""),
                project=(i["fields"].get("project") or {}).get("key", ""),
            )
            for i in data.get("issues", [])
        ]

    async def get_ticket(self, key: str) -> Ticket:
        try:
            issue = await self._get(
                f"/rest/api/3/issue/{key}", {"fields": "summary,description,status,project"}
            )
            comments = await self._get(
                f"/rest/api/3/issue/{key}/comment", {"orderBy": "created", "maxResults": 100}
            )
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code == 404:
                raise TicketNotFoundError(key) from exc
            raise
        f = issue["fields"]
        return Ticket(
            key=issue["key"],
            title=f.get("summary", ""),
            description=adf_to_text(f.get("description")),
            status=(f.get("status") or {}).get("name", ""),
            project=(f.get("project") or {}).get("key", ""),
            url=f"{self._base}/browse/{issue['key']}",
            comments=[
                Comment(
                    author=(c.get("author") or {}).get("displayName", "unknown"),
                    created=c.get("created", ""),
                    body=adf_to_text(c.get("body")),
                )
                for c in comments.get("comments", [])
            ],
        )

    async def aclose(self) -> None:
        await self._client.aclose()


# --- Dev mode: tickets from data/sample_tickets/*.json ---------------------------------


class SampleTicketSource:
    def __init__(self, directory: Path) -> None:
        self._dir = directory

    def _load_all(self) -> list[Ticket]:
        tickets = []
        for path in sorted(self._dir.glob("*.json")):
            if path.name.endswith(".brief.json"):
                continue
            tickets.append(Ticket.model_validate(json.loads(path.read_text(encoding="utf-8"))))
        return tickets

    async def list_todo_tickets(self) -> list[TicketSummary]:
        return self._with_status("to do")

    async def list_in_progress_tickets(self) -> list[TicketSummary]:
        return self._with_status("in progress")

    def _with_status(self, status: str) -> list[TicketSummary]:
        return [
            TicketSummary(key=t.key, title=t.title, status=t.status, project=t.project)
            for t in self._load_all()
            if t.status.lower() == status
        ]

    async def get_ticket(self, key: str) -> Ticket:
        for t in self._load_all():
            if t.key == key:
                return t
        raise TicketNotFoundError(key)


class CachedTicketSource:
    """Remembers Jira's answers for a while so one click does not mean many Jira calls.

    Ticket lists and single tickets (with comments) are kept for `ttl_seconds`; errors are never
    kept. Callers get copies, so changing a result cannot change what is remembered.
    """

    def __init__(
        self,
        inner: TicketSource,
        *,
        ttl_seconds: float,
        max_tickets: int = 200,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._inner = inner
        self._ttl = ttl_seconds
        self._max = max_tickets
        self._clock = clock
        self._tickets: dict[str, tuple[float, Ticket]] = {}
        self._lists: dict[str, tuple[float, list[TicketSummary]]] = {}

    def _fresh(self, stored_at: float) -> bool:
        return self._clock() - stored_at < self._ttl

    async def _list(
        self, name: str, fetch: Callable[[], Awaitable[list[TicketSummary]]]
    ) -> list[TicketSummary]:
        hit = self._lists.get(name)
        if hit and self._fresh(hit[0]):
            return [t.model_copy() for t in hit[1]]
        result = await fetch()
        if self._ttl > 0:
            self._lists[name] = (self._clock(), [t.model_copy() for t in result])
        return result

    async def list_todo_tickets(self) -> list[TicketSummary]:
        return await self._list("todo", self._inner.list_todo_tickets)

    async def list_in_progress_tickets(self) -> list[TicketSummary]:
        return await self._list("in_progress", self._inner.list_in_progress_tickets)

    async def get_ticket(self, key: str) -> Ticket:
        hit = self._tickets.get(key)
        if hit and self._fresh(hit[0]):
            return hit[1].model_copy(deep=True)
        ticket = await self._inner.get_ticket(key)
        if self._ttl > 0:
            self._tickets.pop(key, None)
            while len(self._tickets) >= self._max:
                del self._tickets[next(iter(self._tickets))]  # drop the oldest
            self._tickets[key] = (self._clock(), ticket.model_copy(deep=True))
        return ticket

    def clear(self) -> None:
        self._tickets.clear()
        self._lists.clear()

    async def aclose(self) -> None:
        close = getattr(self._inner, "aclose", None)
        if close:
            await close()


def build_ticket_source(settings: Settings) -> TicketSource:
    if settings.dev_mode:
        return SampleTicketSource(settings.sample_tickets_dir)  # files are free: no cache
    jira = JiraClient(settings)
    if settings.ticket_cache_seconds <= 0:
        return jira
    return CachedTicketSource(jira, ttl_seconds=settings.ticket_cache_seconds)
