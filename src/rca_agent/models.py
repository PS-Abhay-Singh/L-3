"""Domain models. TicketBrief and RCAResult are used as OpenAI Structured Outputs schemas,
so they have no defaults (strict mode requires every field)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Comment(BaseModel):
    author: str
    created: str
    body: str


class Ticket(BaseModel):
    key: str
    title: str
    description: str = ""
    status: str = ""
    project: str = ""
    url: str = ""
    comments: list[Comment] = Field(default_factory=list)


class TicketSummary(BaseModel):
    key: str
    title: str
    status: str
    project: str


class EvidenceNeeded(BaseModel):
    item: str = Field(description="Short name, e.g. 'API gateway logs for the failing request'")
    why: str = Field(description="One sentence: what this will tell us")
    steps: list[str] = Field(
        description="Numbered-style plain steps a non-expert can follow to fetch it, "
        "including where to click/query and the time window to use"
    )


class TicketBrief(BaseModel):
    problem: str = Field(description="The problem in very simple words (2-4 sentences)")
    expected_solution: str = Field(description="What 'fixed' looks like, in simple words")
    known_facts: list[str] = Field(description="Facts stated in the ticket or comments")
    unknowns: list[str] = Field(description="Things NOT stated in the ticket that we still need")
    evidence_needed: list[EvidenceNeeded]


# --- Phase 2 / 3 models (defined now so the API surface is stable) ----------------------


class EvidenceItem(BaseModel):
    checklist_item: str
    content: str
    source: str = "pasted"


class SuspectFile(BaseModel):
    path: str
    reason: str
    commit: str | None


class RCAResult(BaseModel):
    root_cause: str
    evidence: list[str]
    suspect_files: list[SuspectFile]
    confidence: Literal["low", "medium", "high"]
    suggested_fix: str
