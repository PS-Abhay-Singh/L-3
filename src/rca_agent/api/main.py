"""FastAPI backend. Run: uvicorn rca_agent.api.main:app --reload"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from functools import lru_cache

import httpx
from fastapi import Depends, FastAPI, HTTPException

from rca_agent.agent.brief_engine import BriefCache, BriefEngine
from rca_agent.agent.evidence import EvidenceChecker
from rca_agent.agent.rca import RCAEngine, RCAInputError
from rca_agent.agent.ticket_analyzer import AnalysisError, TicketAnalyzer
from rca_agent.agent.trace_analysis import TraceAnalyzer
from rca_agent.api.term_check import router as term_check_router
from rca_agent.config import Settings, get_settings
from rca_agent.integrations.code_source import (
    CodeSource,
    CodeSourceError,
    branch_for,
    build_code_source,
    code_source_name,
)
from rca_agent.integrations.jira import TicketNotFoundError, TicketSource, build_ticket_source
from rca_agent.llm import configured_provider_names
from rca_agent.models import (
    BranchChoice,
    BriefRequest,
    CodeBranches,
    CodeBriefResponse,
    CodeRepos,
    EvidenceAnalysisRequest,
    EvidenceCheck,
    EvidenceCheckRequest,
    RCAReport,
    RCARequest,
    RepoBranches,
    Ticket,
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


@lru_cache
def get_brief_cache() -> BriefCache:
    return BriefCache()


def get_brief_engine(
    source: CodeSource = Depends(get_code_source),
    cache: BriefCache = Depends(get_brief_cache),
) -> BriefEngine:
    return BriefEngine(get_settings(), source=source, cache=cache)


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
async def clear_ticket_cache(
    source: TicketSource = Depends(get_ticket_source),
    briefs: BriefCache = Depends(get_brief_cache),
) -> dict[str, bool]:
    """Forget remembered Jira answers and code briefs so the next request starts fresh."""
    briefs.clear()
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


@app.post("/tickets/{key}/brief", response_model=CodeBriefResponse)
async def brief_ticket(
    key: str,
    body: BriefRequest | None = None,
    source: TicketSource = Depends(get_ticket_source),
    analyzer: TicketAnalyzer = Depends(get_analyzer),
    engine: BriefEngine = Depends(get_brief_engine),
) -> CodeBriefResponse:
    """The brief from the ticket text alone (no body), or from the working branch's code."""
    ticket = await get_ticket(key, source)
    try:
        if body is not None and body.use_code:
            return await engine.generate(ticket, body)
        brief, info = await analyzer.brief_with_info(ticket)
        return CodeBriefResponse(**brief.model_dump(), llm=info)
    except RCAInputError as exc:
        raise HTTPException(exc.status, str(exc)) from exc
    except CodeSourceError as exc:
        raise HTTPException(502, str(exc)) from exc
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


BRANCH_LIST_LIMIT = 50


@app.get("/tickets/{key}/code-branches", response_model=CodeBranches)
async def code_branches(
    key: str,
    q: str = "",
    branch: str = "",
    source: TicketSource = Depends(get_ticket_source),
    code: CodeSource = Depends(get_code_source),
    settings: Settings = Depends(get_settings),
) -> CodeBranches:
    """Branches of the ticket's repos for the branch picker, newest first, filtered by `q`.

    For the chosen `branch` (else CODE_BRANCH) each repo also reports the commit it points to, or
    nothing when that repo does not have it. A repo that cannot be listed says why; the rest load.
    """
    ticket = await get_ticket(key, source)
    repos: list[RepoBranches] = []
    for repo in code.repos_for_project(ticket.project):
        entry = RepoBranches(repo=repo, branches=[])
        try:
            found = await code.list_branches(repo, q, BRANCH_LIST_LIMIT)
            entry.branches = [
                BranchChoice(name=b.name, commit=b.commit, date=b.date) for b in found
            ]
        except CodeSourceError as exc:
            entry.error = str(exc)
        wanted = branch_for(settings, repo, branch)
        if wanted and not entry.error:
            try:
                name, commit = await code.resolve_ref(repo, wanted)
                entry.selected = BranchChoice(name=name, commit=commit or "", date="")
            except CodeSourceError:
                entry.selected = None  # this repo does not have the branch
        repos.append(entry)
    return CodeBranches(source=code.name, default_branch=settings.code_branch, repos=repos)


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
