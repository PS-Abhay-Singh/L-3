"""FastAPI backend. Run: uvicorn rca_agent.api.main:app --reload"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache

import httpx
from fastapi import Depends, FastAPI, HTTPException

from rca_agent.agent.evidence import EvidenceChecker
from rca_agent.agent.ticket_analyzer import AnalysisError, TicketAnalyzer
from rca_agent.agent.trace_analysis import TraceAnalyzer
from rca_agent.config import Settings, get_settings
from rca_agent.integrations.jira import TicketNotFoundError, TicketSource, build_ticket_source
from rca_agent.llm import configured_provider_names
from rca_agent.models import (
    EvidenceCheck,
    EvidenceCheckRequest,
    Ticket,
    TicketBriefResponse,
    TicketSummary,
    TraceAnalysis,
    TraceAnalysisRequest,
    TraceChatRequest,
    TraceChatResponse,
)


@lru_cache
def get_ticket_source() -> TicketSource:
    return build_ticket_source(get_settings())


@lru_cache
def get_analyzer() -> TicketAnalyzer:
    return TicketAnalyzer(get_settings())


@lru_cache
def get_evidence_checker() -> EvidenceChecker:
    return EvidenceChecker(get_settings())


@lru_cache
def get_trace_analyzer() -> TraceAnalyzer:
    return TraceAnalyzer(get_settings())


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
    providers = configured_provider_names(settings)  # in the order they are tried
    return {
        "status": "ok",
        "dev_mode": settings.dev_mode,
        "openai_configured": settings.openai_api_key is not None,
        "providers": providers,
        "fallback_configured": len(providers) > 1,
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


@app.post("/tickets/{key}/brief", response_model=TicketBriefResponse)
async def brief_ticket(
    key: str,
    source: TicketSource = Depends(get_ticket_source),
    analyzer: TicketAnalyzer = Depends(get_analyzer),
) -> TicketBriefResponse:
    ticket = await get_ticket(key, source)
    try:
        brief, info = await analyzer.brief_with_info(ticket)
        return TicketBriefResponse(**brief.model_dump(), llm=info)
    except AnalysisError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/tickets/{key}/evidence/check", response_model=EvidenceCheck)
async def check_evidence(
    key: str,
    body: EvidenceCheckRequest,
    source: TicketSource = Depends(get_ticket_source),
    checker: EvidenceChecker = Depends(get_evidence_checker),
) -> EvidenceCheck:
    ticket = await get_ticket(key, source)
    try:
        return await checker.check(ticket, body)
    except AnalysisError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/tickets/{key}/trace-analysis", response_model=TraceAnalysis)
async def analyze_traces(
    key: str,
    body: TraceAnalysisRequest,
    source: TicketSource = Depends(get_ticket_source),
    analyzer: TraceAnalyzer = Depends(get_trace_analyzer),
) -> TraceAnalysis:
    ticket = await get_ticket(key, source)
    try:
        return await analyzer.analyze(ticket, body)
    except AnalysisError as exc:
        raise HTTPException(503, str(exc)) from exc


@app.post("/tickets/{key}/trace-chat", response_model=TraceChatResponse)
async def chat_about_traces(
    key: str,
    body: TraceChatRequest,
    source: TicketSource = Depends(get_ticket_source),
    analyzer: TraceAnalyzer = Depends(get_trace_analyzer),
) -> TraceChatResponse:
    ticket = await get_ticket(key, source)
    try:
        return await analyzer.chat(ticket, body)
    except AnalysisError as exc:
        raise HTTPException(503, str(exc)) from exc
