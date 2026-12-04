"""Read-only OpenSearch client. It only searches one index, with fixed query templates.

The file name and the terms are put into JSON fields (`term`, `prefix`, `match_phrase`), never into
a query string, so nothing a user types can change the shape of a query.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from typing import Any, Literal
from urllib.parse import quote

import httpx

from rca_agent.config import Settings

RETRY_DELAY_SECONDS = 0.5
PAGE_SIZE = 500
MAX_FILE_MATCHES = 20
HL_OPEN = ""  # private-use markers around highlighted words; unlikely in report text
HL_CLOSE = ""
_RETRY_STATUSES = {429, 500, 502, 503, 504}

Kind = Literal["not_configured", "auth", "unreachable", "timeout", "server"]


class TermCheckError(Exception):
    """Something outside our control failed; the message says what to fix."""

    def __init__(self, kind: Kind, message: str) -> None:
        super().__init__(message)
        self.kind: Kind = kind


@dataclass(frozen=True)
class RawHit:
    chunk: int | None
    snippet: str  # highlighted words are wrapped in HL_OPEN / HL_CLOSE


@dataclass(frozen=True)
class Chunk:
    number: int
    text: str


def verify_option(settings: Settings) -> bool | str:
    if not settings.opensearch_verify_certs:
        return False
    if settings.opensearch_ca_certs:
        return str(settings.opensearch_ca_certs)  # a private certificate authority
    return True


def check_url(url: str) -> None:
    """The address must be http(s)://host[:port] and nothing more; we add the path ourselves."""
    try:
        parsed = httpx.URL(url.strip())
    except httpx.InvalidURL as exc:
        raise TermCheckError(
            "not_configured", f"OPENSEARCH_URL is not a valid address ({exc})."
        ) from exc
    if parsed.scheme not in ("http", "https") or not parsed.host:
        raise TermCheckError(
            "not_configured",
            "OPENSEARCH_URL must start with https:// (or http://), for example "
            "https://your-host.us-east-1.es.amazonaws.com",
        )
    if parsed.path not in ("", "/") or parsed.query or parsed.fragment:
        raise TermCheckError(
            "not_configured",
            "OPENSEARCH_URL must be the host address only, for example "
            "https://your-host.us-east-1.es.amazonaws.com (no /_dashboards or other path).",
        )


def _as_int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


class OpenSearchClient:
    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        if not (
            settings.opensearch_url and settings.opensearch_user and settings.opensearch_password
        ):
            raise TermCheckError(
                "not_configured",
                "Set OPENSEARCH_URL, OPENSEARCH_USER and OPENSEARCH_PASSWORD in .env.",
            )
        check_url(settings.opensearch_url)
        self._chunk_field = settings.opensearch_chunk_field
        self._max_snippets = settings.opensearch_max_snippets
        self._max_chunks = settings.opensearch_max_chunks
        self._timeout = settings.opensearch_timeout_seconds
        self._path = f"/{quote(settings.opensearch_index, safe='')}/_search"
        self._client = client or httpx.AsyncClient(
            base_url=settings.opensearch_url.rstrip("/"),
            auth=(settings.opensearch_user, settings.opensearch_password.get_secret_value()),
            headers={"Accept": "application/json"},
            timeout=settings.opensearch_timeout_seconds,
            verify=verify_option(settings),
        )

    # --- the three searches ---------------------------------------------------------------

    async def find_files(self, name: str) -> list[str]:
        """File names that equal `name`, else the ones that start with it (at most 20)."""
        for query in (
            {"term": {"file_name.keyword": name}},
            {"prefix": {"file_name.keyword": {"value": name}}},
        ):
            body = {
                "size": 0,
                "query": query,
                "aggs": {
                    "files": {"terms": {"field": "file_name.keyword", "size": MAX_FILE_MATCHES}}
                },
            }
            data = await self._search(body)
            found = _bucket_names(data)
            if found:
                return found
        return []

    async def phrase_search(self, file_name: str, phrases: list[str]) -> tuple[int, list[RawHit]]:
        """Chunks of the file that contain any of the phrases: the total and the first few."""
        matches = [{"match_phrase": {"content": p}} for p in phrases]
        condition: dict[str, Any] = (
            {"must": matches}
            if len(matches) == 1
            else {"should": matches, "minimum_should_match": 1}
        )
        body = {
            "size": self._max_snippets,
            "track_total_hits": True,
            "_source": [self._chunk_field, "file_name"],  # never the report text
            "query": {
                "bool": {"filter": [{"term": {"file_name.keyword": file_name}}], **condition}
            },
            "highlight": {
                "pre_tags": [HL_OPEN],
                "post_tags": [HL_CLOSE],
                "fields": {"content": {"fragment_size": 200, "number_of_fragments": 1}},
            },
            "sort": [{self._chunk_field: "asc"}],
        }
        data = await self._search(body)
        outer = data.get("hits")
        outer = outer if isinstance(outer, dict) else {}
        total = outer.get("total")
        count = _as_int(total.get("value")) if isinstance(total, dict) else _as_int(total)
        found: list[RawHit] = []
        for hit in outer.get("hits") or []:
            if not isinstance(hit, dict):
                continue
            source = hit.get("_source")
            number = _as_int(source.get(self._chunk_field)) if isinstance(source, dict) else None
            highlight = hit.get("highlight")
            fragments = highlight.get("content") if isinstance(highlight, dict) else None
            snippet = str(fragments[0]) if isinstance(fragments, list) and fragments else ""
            found.append(RawHit(chunk=number, snippet=snippet))
        return (count if count is not None else len(found)), found

    async def iter_chunks(self, file_name: str) -> tuple[list[Chunk], bool]:
        """Every chunk of the file in order (up to the cap). The bool is True when it was cut."""
        chunks: list[Chunk] = []
        after: list[Any] | None = None
        while True:
            room = self._max_chunks - len(chunks)
            size = min(PAGE_SIZE, room + 1)  # one extra shows whether the file goes on
            body: dict[str, Any] = {
                "size": size,
                "_source": [self._chunk_field, "content"],
                "query": {"bool": {"filter": [{"term": {"file_name.keyword": file_name}}]}},
                "sort": [{self._chunk_field: "asc"}],
            }
            if after is not None:
                body["search_after"] = after
            outer = (await self._search(body)).get("hits")
            page = (
                [h for h in (outer.get("hits") or []) if isinstance(h, dict)]
                if isinstance(outer, dict)
                else []
            )
            last_sort = page[-1].get("sort") if page else None
            if after is not None and last_sort == after:
                return chunks, False  # the same page again: duplicate chunk numbers, stop
            for hit in page:
                source = hit.get("_source")
                if not isinstance(source, dict):
                    continue
                if len(chunks) >= self._max_chunks:
                    return chunks, True
                number = _as_int(source.get(self._chunk_field))
                chunks.append(
                    Chunk(
                        number if number is not None else len(chunks) + 1,
                        str(source.get("content") or ""),
                    )
                )
            if len(page) < size or not isinstance(last_sort, list):
                return chunks, False
            after = last_sort

    async def aclose(self) -> None:
        await self._client.aclose()

    # --- the one place a request leaves ----------------------------------------------------

    async def _search(self, body: dict[str, Any]) -> dict[str, Any]:
        """POST a search. One retry on 429/5xx or a network error; errors say what to fix."""
        for attempt in (1, 2):
            try:
                response = await self._client.post(self._path, json=body)
            except httpx.TimeoutException as exc:
                raise TermCheckError(
                    "timeout", f"OpenSearch took too long to answer (over {self._timeout:g} s)."
                ) from exc
            except httpx.TransportError as exc:
                if attempt == 1:
                    await asyncio.sleep(RETRY_DELAY_SECONDS)
                    continue
                raise TermCheckError(
                    "unreachable",
                    f"Cannot reach OpenSearch ({type(exc).__name__}): check OPENSEARCH_URL, "
                    "your VPN, and OPENSEARCH_CA_CERTS if the certificate is private.",
                ) from exc
            if response.status_code in _RETRY_STATUSES and attempt == 1:
                await asyncio.sleep(RETRY_DELAY_SECONDS)
                continue
            break
        status = response.status_code
        if status in (401, 403):
            raise TermCheckError(
                "auth",
                "OpenSearch rejected the login: check OPENSEARCH_USER and OPENSEARCH_PASSWORD, "
                "and that the user may search the index.",
            )
        if status == 404:
            raise TermCheckError(
                "server", "OpenSearch could not find the index (check OPENSEARCH_INDEX)."
            )
        if status >= 400:
            raise TermCheckError("server", f"OpenSearch returned HTTP {status}.")
        try:
            data = response.json()
        except ValueError as exc:
            raise TermCheckError("server", "OpenSearch sent a reply that is not JSON.") from exc
        return data if isinstance(data, dict) else {}


def _bucket_names(data: dict[str, Any]) -> list[str]:
    aggregations = data.get("aggregations")
    files = aggregations.get("files") if isinstance(aggregations, dict) else None
    buckets = files.get("buckets") if isinstance(files, dict) else None
    names = [str(b.get("key")) for b in buckets or [] if isinstance(b, dict) and b.get("key")]
    return names[:MAX_FILE_MATCHES]
