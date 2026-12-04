"""Term-check endpoints. Self-contained: nothing here touches tickets, Jira or AI."""

from __future__ import annotations

from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException

from rca_agent.config import Settings, get_settings
from rca_agent.term_check.checker import check_terms
from rca_agent.term_check.client import OpenSearchClient, TermCheckError
from rca_agent.term_check.models import TermCheckRequest, TermCheckResponse

router = APIRouter(prefix="/term-check", tags=["term-check"])


def _http(exc: TermCheckError) -> HTTPException:
    # Not configured is "this feature is off" (503); everything else is OpenSearch's side (502).
    return HTTPException(503 if exc.kind == "not_configured" else 502, str(exc))


async def get_term_client(
    settings: Settings = Depends(get_settings),
) -> AsyncIterator[OpenSearchClient]:
    """One client per request, closed afterwards: the app's start-up and shutdown stay untouched."""
    try:
        client = OpenSearchClient(settings)
    except TermCheckError as exc:
        raise _http(exc) from exc
    try:
        yield client
    finally:
        await client.aclose()


@router.get("/status")
async def term_check_status(settings: Settings = Depends(get_settings)) -> dict[str, object]:
    configured = bool(
        settings.opensearch_url and settings.opensearch_user and settings.opensearch_password
    )
    return {"configured": configured, "index": settings.opensearch_index}


@router.post("", response_model=TermCheckResponse)
async def term_check(
    request: TermCheckRequest,
    client: OpenSearchClient = Depends(get_term_client),
    settings: Settings = Depends(get_settings),
) -> TermCheckResponse:
    try:
        return await check_terms(client, request, max_snippets=settings.opensearch_max_snippets)
    except TermCheckError as exc:
        raise _http(exc) from exc
