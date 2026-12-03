"""FastAPI backend. Run: uvicorn rca_agent.api.main:app --reload"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache

import httpx
from fastapi import Depends, FastAPI, HTTPException

from rca_agent.agent.ticket_analyzer import AnalysisError, TicketAnalyzer
from rca_agent.config import Settings, get_settings
from rca_agent.integrations.jira import TicketNotFoundError, TicketSource, build_ticket_source
from rca_agent.models import Ticket, TicketBrief, TicketSummary


@lru_cache
def get_ticket_source() -> TicketSource:
    return build_ticket_source(get_settings())


@lru_cache
def get_analyzer() -> TicketAnalyzer:
    return TicketAnalyzer(get_settings())


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    source = get_ticket_source()
    close = getattr(source, "aclose", None)
    if close:
        await close()


app = FastAPI(title="Ticket RCA Agent", version="0.1.0", lifespan=lifespan)


@app.get("/health")
async def health(settings: Settings = Depends(get_settings)) -> dict[str, object]:
    return {
        "status": "ok",
        "dev_mode": settings.dev_mode,
        "openai_configured": settings.openai_api_key is not None,
    }


@app.get("/tickets", response_model=list[TicketSummary])
async def list_tickets(source: TicketSource = Depends(get_ticket_source)) -> list[TicketSummary]:
    try:
        return await source.list_todo_tickets()
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Jira request failed: {exc}") from exc


@app.get("/tickets/{key}", response_model=Ticket)
async def get_ticket(key: str, source: TicketSource = Depends(get_ticket_source)) -> Ticket:
    try:
        return await source.get_ticket(key)
    except TicketNotFoundError as exc:
        raise HTTPException(404, f"Ticket {key} not found") from exc
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Jira request failed: {exc}") from exc


@app.post("/tickets/{key}/brief", response_model=TicketBrief)
async def brief_ticket(
    key: str,
    source: TicketSource = Depends(get_ticket_source),
    analyzer: TicketAnalyzer = Depends(get_analyzer),
) -> TicketBrief:
    ticket = await get_ticket(key, source)
    try:
        return await analyzer.brief(ticket)
    except AnalysisError as exc:
        raise HTTPException(503, str(exc)) from exc
