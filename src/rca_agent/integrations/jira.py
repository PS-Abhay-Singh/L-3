"""Read-only Jira Cloud client plus a file-backed source for dev mode.

Only GET requests are ever issued. The API token needs no write scopes.
"""

from __future__ import annotations

import json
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


def build_ticket_source(settings: Settings) -> TicketSource:
    if settings.dev_mode:
        return SampleTicketSource(settings.sample_tickets_dir)
    return JiraClient(settings)
