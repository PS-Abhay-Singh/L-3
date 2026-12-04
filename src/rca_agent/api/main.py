"""FastAPI backend. Run: uvicorn rca_agent.api.main:app --reload"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache

import httpx
from fastapi import Depends, FastAPI, HTTPException

from rca_agent.agent.evidence import EvidenceChecker
from rca_agent.agent.rca import RCAEngine, RCAInputError
from rca_agent.agent.ticket_analyzer import AnalysisError, TicketAnalyzer
from rca_agent.agent.trace_analysis import TraceAnalyzer
from rca_agent.api.term_check import router as term_check_router
from rca_agent.config import Settings, get_settings
from rca_agent.integrations.code_source import (
    CodeSource,
    CodeSourceError,
    build_code_source,
    code_source_name,
)
from rca_agent.integrations.jira import TicketNotFoundError, TicketSource, build_ticket_source
from rca_agent.llm import configured_provider_names
from rca_agent.models import (
    CodeRepos,
    EvidenceAnalysisRequest,
    EvidenceCheck,
    EvidenceCheckRequest,
    RCAReport,
    RCARequest,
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


@lru_cache
def get_code_source() -> CodeSource:
    try:
        return build_code_source(get_settings())
    except CodeSourceError as exc:
        raise HTTPException(502, str(exc)) from exc


def get_rca_engine(source: CodeSource = Depends(get_code_source)) -> RCAEngine:
    return RCAEngine(get_settings(), source=source)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    yield
    for getter in (get_ticket_source, get_code_source):
        if getter.cache_info().currsize:  # only close what was actually opened
            close = getattr(getter(), "aclose", None)
            if close:
                await close()


app = FastAPI(title="Ticket RCA Agent", version="0.1.0", lifespan=lifespan)
app.include_router(term_check_router)  # the separate term-check feature


@app.get("/health")
async def health(settings: Settings = Depends(get_settings)) -> dict[str, object]:
    providers = configured_provider_names(settings)  # in the order they are tried
    return {
        "status": "ok",
        "dev_mode": settings.dev_mode,
        "openai_configured": settings.openai_api_key is not None,
        "providers": providers,
        "fallback_configured": len(providers) > 1,
        "code_source": code_source_name(settings),
    }


@app.get("/tickets", response_model=list[TicketSummary])
async def list_tickets(source: TicketSource = Depends(get_ticket_source)) -> list[TicketSummary]:
    try:
        return await source.list_todo_tickets()
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Jira request failed: {exc}") from exc


@app.get("/tickets/in-progress", response_model=list[TicketSummary])
async def list_in_progress_tickets(
    source: TicketSource = Depends(get_ticket_source),
) -> list[TicketSummary]:
    """The caller's In Progress tickets. Declared before /tickets/{key} so it is not a key."""
    try:
        return await source.list_in_progress_tickets()
    except httpx.HTTPError as exc:
        raise HTTPException(502, f"Jira request failed: {exc}") from exc


@app.post("/cache/clear")
async def clear_ticket_cache(source: TicketSource = Depends(get_ticket_source)) -> dict[str, bool]:
    """Forget remembered Jira answers so the next request asks Jira again."""
    clear = getattr(source, "clear", None)
    if clear is None:
        return {"cleared": False}  # dev mode reads local files: nothing is cached
    clear()
    return {"cleared": True}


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


@app.post("/tickets/{key}/evidence/culprit", response_model=TraceAnalysis)
async def culprit_from_evidence(
    key: str,
    body: EvidenceAnalysisRequest,
    source: TicketSource = Depends(get_ticket_source),
    analyzer: TraceAnalyzer = Depends(get_trace_analyzer),
) -> TraceAnalysis:
    ticket = await get_ticket(key, source)
    try:
        return await analyzer.analyze_evidence(ticket, body)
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


@app.get("/tickets/{key}/code-repos", response_model=CodeRepos)
async def code_repos(
    key: str,
    source: TicketSource = Depends(get_ticket_source),
    code: CodeSource = Depends(get_code_source),
    settings: Settings = Depends(get_settings),
) -> CodeRepos:
    ticket = await get_ticket(key, source)
    return CodeRepos(
        source=code.name,
        repos=code.repos_for_project(ticket.project),
        providers=configured_provider_names(settings),
    )


@app.post("/tickets/{key}/rca", response_model=RCAReport)
async def generate_rca(
    key: str,
    body: RCARequest,
    source: TicketSource = Depends(get_ticket_source),
    engine: RCAEngine = Depends(get_rca_engine),
) -> RCAReport:
    ticket = await get_ticket(key, source)
    try:
        return await engine.generate(ticket, body)
    except RCAInputError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    except CodeSourceError as exc:
        raise HTTPException(502, str(exc)) from exc
    except AnalysisError as exc:
        raise HTTPException(503, str(exc)) from exc
