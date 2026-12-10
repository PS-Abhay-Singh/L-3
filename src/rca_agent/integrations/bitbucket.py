"""Read-only Bitbucket Cloud client (REST 2.0). Only GET requests are ever made."""

from __future__ import annotations

import asyncio
import re
from typing import Any, Literal
from urllib.parse import quote

import httpx

from rca_agent.config import Settings
from rca_agent.integrations.code_source import (
    BranchInfo,
    CodeSourceError,
    CommitInfo,
    decode_code,
    is_code_path,
)

API_BASE = "https://api.bitbucket.org/2.0"
RETRY_DELAY_SECONDS = 0.5
_RETRY_STATUSES = {429, 500, 502, 503, 504}
_PAGE_SIZE = 100
_MAX_DEPTH = 10
_EXTRA_PAGES = 5  # pages allowed beyond what the file cap needs, for vendored files in between


class BitbucketClient:
    name: Literal["bitbucket", "sample"] = "bitbucket"

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        if not (
            settings.bitbucket_workspace
            and settings.bitbucket_email
            and settings.bitbucket_api_token
        ):
            raise CodeSourceError(
                "Set BITBUCKET_WORKSPACE, BITBUCKET_EMAIL and BITBUCKET_API_TOKEN in .env."
            )
        self._workspace = settings.bitbucket_workspace
        self._map = settings.project_repo_map
        self._max_listing = settings.max_code_listing
        self._max_file_bytes = settings.max_code_file_bytes
        self._client = client or httpx.AsyncClient(
            base_url=API_BASE,
            auth=(settings.bitbucket_email, settings.bitbucket_api_token.get_secret_value()),
            headers={"Accept": "application/json"},
            timeout=settings.bitbucket_timeout_seconds,
        )

    def repos_for_project(self, project: str) -> list[str]:
        return list(self._map.get(project, []))

    async def default_ref(self, repo: str) -> str:
        response = await self._get(self._repo_path(repo))
        data = _json(response)
        main = data.get("mainbranch")
        name = main.get("name") if isinstance(main, dict) else None
        return str(name) if name else "main"

    async def head_commit(self, repo: str, ref: str) -> str | None:
        response = await self._get(f"{self._repo_path(repo)}/commits/{_ref(ref)}", {"pagelen": 1})
        values = _json(response).get("values")
        if isinstance(values, list) and values and isinstance(values[0], dict):
            return str(values[0].get("hash") or "") or None
        return None

    async def resolve_ref(self, repo: str, branch: str) -> tuple[str, str | None]:
        """The commit a branch (or a commit id) points to now; every later read uses that commit."""
        name = branch.strip()
        if not name:
            raise CodeSourceError("No branch was given.")
        # The name goes in a query value, where slashes (backup/prod/...) are safe.
        response = await self._get(
            f"{self._repo_path(repo)}/commits", {"include": name, "pagelen": 1}, missing_ok=True
        )
        values = _json(response).get("values") if response is not None else None
        first = values[0] if isinstance(values, list) and values else None
        commit = str(first.get("hash") or "") if isinstance(first, dict) else ""
        if not commit:
            raise CodeSourceError(
                f"Branch '{name}' was not found in repository '{repo}' (workspace "
                f"'{self._workspace}'). Check the name, or pick another branch."
            )
        return name, commit

    async def list_branches(self, repo: str, query: str, limit: int) -> list[BranchInfo]:
        params: dict[str, Any] = {"pagelen": max(1, min(limit, _PAGE_SIZE)), "sort": "-target.date"}
        text = query.replace('"', "").replace("\\", "").strip()  # nothing that can end the quote
        if text:
            params["q"] = f'name ~ "{text}"'
        data = _json(await self._get(f"{self._repo_path(repo)}/refs/branches", params))
        found: list[BranchInfo] = []
        for value in data.get("values", []):
            if not isinstance(value, dict) or not value.get("name"):
                continue
            target = value.get("target")
            target = target if isinstance(target, dict) else {}
            found.append(
                BranchInfo(
                    str(value["name"]), str(target.get("hash") or ""), str(target.get("date") or "")
                )
            )
        return found

    async def list_files(self, repo: str, ref: str) -> tuple[list[str], bool]:
        url: str = f"{self._repo_path(repo)}/src/{_ref(ref)}/"
        params: dict[str, Any] | None = {"pagelen": _PAGE_SIZE, "max_depth": _MAX_DEPTH}
        paths: list[str] = []
        # Vendored and non-code files do not count towards the cap, so pages are capped too.
        pages_left = self._max_listing // _PAGE_SIZE + _EXTRA_PAGES
        while url:
            if pages_left <= 0:
                return paths, True
            pages_left -= 1
            data = _json(await self._get(url, params))
            for value in data.get("values", []):
                if not isinstance(value, dict) or value.get("type") != "commit_file":
                    continue
                path = str(value.get("path") or "")
                if not is_code_path(path):
                    continue
                if len(paths) >= self._max_listing:
                    return paths, True
                paths.append(path)
            url, params = str(data.get("next") or ""), None  # `next` already carries its query
            if url and len(paths) >= self._max_listing:
                return paths, True
        return paths, False

    async def read_file(self, repo: str, path: str, ref: str) -> str | None:
        if not is_code_path(path):
            return None  # secret-looking and vendored files are never requested
        url = f"{self._repo_path(repo)}/src/{_ref(ref)}/{quote(path, safe='/')}"
        response = await self._get(url, missing_ok=True)
        if response is None:
            return None
        return decode_code(response.content, self._max_file_bytes)

    async def recent_commits(
        self, repo: str, ref: str, path: str | None, limit: int = 5
    ) -> list[CommitInfo]:
        params: dict[str, Any] = {"pagelen": limit}
        if path:
            params["path"] = path
        response = await self._get(f"{self._repo_path(repo)}/commits/{_ref(ref)}", params)
        commits: list[CommitInfo] = []
        for value in _json(response).get("values", []):
            if not isinstance(value, dict):
                continue
            author = value.get("author")
            raw = author.get("raw") if isinstance(author, dict) else ""
            message = str(value.get("message") or "").strip().splitlines()
            commits.append(
                CommitInfo(
                    sha=str(value.get("hash") or ""),
                    date=str(value.get("date") or ""),
                    author=str(raw or ""),
                    message=message[0] if message else "",
                )
            )
        return [c for c in commits if c.sha]

    async def find_pull_requests(self, repo: str, ticket_key: str) -> list[str]:
        key = re.sub(r"[^A-Za-z0-9-]", "", ticket_key)
        if not key:
            return []
        params = [
            ("q", f'title ~ "{key}"'),
            ("state", "OPEN"),
            ("state", "MERGED"),
            ("state", "DECLINED"),
            ("pagelen", "10"),
        ]
        try:
            response = await self._get(f"{self._repo_path(repo)}/pullrequests", params)
        except CodeSourceError:
            return []  # related pull requests are a bonus, never a reason to fail
        found = []
        for value in _json(response).get("values", []):
            if isinstance(value, dict):
                found.append(f"#{value.get('id')} {value.get('title')} ({value.get('state')})")
        return found

    async def aclose(self) -> None:
        await self._client.aclose()

    def _repo_path(self, repo: str) -> str:
        return f"/repositories/{quote(self._workspace, safe='')}/{quote(repo, safe='')}"

    async def _get(
        self,
        url: str,
        params: Any = None,
        *,
        missing_ok: bool = False,
    ) -> Any:
        """GET with one retry on 429/5xx or a network error. Errors say what to fix."""
        for attempt in (1, 2):
            try:
                response = await self._client.get(url, params=params)
            except httpx.TransportError as exc:
                if attempt == 1:
                    await asyncio.sleep(RETRY_DELAY_SECONDS)
                    continue
                raise CodeSourceError(f"Cannot reach Bitbucket ({type(exc).__name__}).") from exc
            if response.status_code in _RETRY_STATUSES:
                if attempt == 1:
                    await asyncio.sleep(RETRY_DELAY_SECONDS)
                    continue
                raise CodeSourceError(
                    f"Bitbucket is not responding (HTTP {response.status_code}). Try again later."
                )
            break
        status = response.status_code
        if status == 404 and missing_ok:
            return None
        if status == 401:
            raise CodeSourceError(
                "Bitbucket rejected the token (check BITBUCKET_EMAIL / BITBUCKET_API_TOKEN)."
            )
        if status == 403:
            raise CodeSourceError(
                "Bitbucket denied access: the token needs the read:repository and "
                "read:pullrequest scopes."
            )
        if status == 404:
            raise CodeSourceError(
                f"Bitbucket could not find that repository or branch in workspace "
                f"'{self._workspace}' (check PROJECT_REPO_MAP and BITBUCKET_WORKSPACE)."
            )
        if status >= 400:
            raise CodeSourceError(f"Bitbucket returned HTTP {status}.")
        return response


def _ref(ref: str) -> str:
    return quote(ref, safe="")


def _json(response: Any) -> dict[str, Any]:
    try:
        data = response.json()
    except ValueError as exc:
        raise CodeSourceError("Bitbucket sent a reply that is not JSON.") from exc
    return data if isinstance(data, dict) else {}
