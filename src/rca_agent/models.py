"""Domain models. TicketBrief and the LLM* models are used as OpenAI Structured Outputs schemas,
so they have no defaults (strict mode requires every field)."""

from __future__ import annotations

import base64
import binascii
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field, model_validator

from rca_agent.llm.models import LLMInfo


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


class TicketBriefResponse(TicketBrief):
    """What the brief endpoint returns: the brief plus which AI provider produced it.

    `TicketBrief` itself stays the Structured Outputs schema, so it carries no `llm` field.
    """

    llm: LLMInfo | None = None


# --- Phase 2 / 3 models (defined now so the API surface is stable) ----------------------


EvidenceStatus = Literal["ok", "needs_more", "missing", "skipped"]

MAX_EVIDENCE_CONTENT_CHARS = 1_000_000
MAX_EVIDENCE_ITEMS = 10
MAX_PARTS_PER_ITEM = 10
MAX_IMAGE_BYTES = 5_000_000
MAX_IMAGE_B64_CHARS = 4 * ((MAX_IMAGE_BYTES + 2) // 3)
MAX_IMAGES_PER_REQUEST = 5
# The first bytes of each allowed image type, so a renamed file is not sent as an image.
IMAGE_SIGNATURES = {"image/png": b"\x89PNG\r\n\x1a\n", "image/jpeg": b"\xff\xd8\xff"}


class EvidencePart(BaseModel):
    """One uploaded file for a checklist item: a text file (`content`) or an image."""

    name: str = Field(max_length=200)
    content: str = Field(default="", max_length=MAX_EVIDENCE_CONTENT_CHARS)
    image_b64: str | None = Field(default=None, max_length=MAX_IMAGE_B64_CHARS)
    image_mime: str | None = None

    @property
    def is_image(self) -> bool:
        return self.image_b64 is not None

    @model_validator(mode="after")
    def _check_image(self) -> EvidencePart:
        if self.image_b64 is None:
            if self.image_mime is not None:
                raise ValueError("image_mime without image_b64")
            return self
        if self.content:
            raise ValueError("A part is either a text file or an image, not both")
        signature = IMAGE_SIGNATURES.get(self.image_mime or "")
        if signature is None:
            raise ValueError("Images must be PNG or JPEG")
        try:
            raw = base64.b64decode(self.image_b64, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("image_b64 is not valid base64") from exc
        if not raw.startswith(signature):
            raise ValueError("The file contents do not match the image type")
        return self


class EvidenceItem(BaseModel):
    checklist_item: str
    content: str = Field(default="", max_length=MAX_EVIDENCE_CONTENT_CHARS)  # pasted text
    parts: list[EvidencePart] = Field(default_factory=list, max_length=MAX_PARTS_PER_ITEM)
    source: str = "pasted"
    skipped: bool = False
    skip_reason: str | None = None

    @model_validator(mode="after")
    def _check_total_size(self) -> EvidenceItem:
        total = len(self.content) + sum(len(p.content) for p in self.parts)
        if total > MAX_EVIDENCE_CONTENT_CHARS:
            raise ValueError("Evidence for one item is larger than 1 MB in total")
        return self


class EvidenceCheckRequest(BaseModel):
    brief: TicketBrief
    evidence: list[EvidenceItem] = Field(max_length=MAX_EVIDENCE_ITEMS)
    window_start: datetime | None = None
    window_end: datetime | None = None
    example_id: str | None = None

    @model_validator(mode="after")
    def _validate_request(self) -> EvidenceCheckRequest:
        if self.window_start and self.window_end:
            # Naive datetimes are UTC; compare on a common footing.
            if _as_utc(self.window_start) > _as_utc(self.window_end):
                raise ValueError("window_start must not be after window_end")
        images = sum(1 for e in self.evidence for p in e.parts if p.is_image)
        if images > MAX_IMAGES_PER_REQUEST:
            raise ValueError(f"At most {MAX_IMAGES_PER_REQUEST} images per check")
        known = {e.item for e in self.brief.evidence_needed}
        seen: set[str] = set()
        for item in self.evidence:
            if item.checklist_item not in known:
                raise ValueError(f"Unknown checklist item: {item.checklist_item!r}")
            if item.checklist_item in seen:
                raise ValueError(f"Duplicate evidence for: {item.checklist_item!r}")
            seen.add(item.checklist_item)
        return self


class ItemVerdict(BaseModel):
    checklist_item: str
    status: EvidenceStatus
    detected_format: str
    findings: list[str]
    problems: list[str]


class EvidenceCheck(BaseModel):
    items: list[ItemVerdict]
    follow_up_questions: list[str]
    ready_for_rca: bool  # True when at least one item is OK: gaps are warnings, not blockers
    proceed_warnings: list[str] = Field(default_factory=list)  # what lowers confidence
    ai_reviewed: bool
    redactions: int
    summary: str
    llm: LLMInfo | None = None  # which AI provider reviewed it (None: rules only, no AI ran)
    vision_llm: LLMInfo | None = None  # which AI provider read the images (None: no images)


class ItemReview(BaseModel):
    checklist_item: str
    status: Literal["ok", "needs_more"]
    reason: str
    follow_ups: list[str]


class LLMEvidenceReview(BaseModel):
    """Structured Outputs schema for the model's evidence review (no defaults)."""

    items: list[ItemReview]
    overall_gaps: list[str]


def _as_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


# --- Trace mode: culprit analysis and the confirmation chat -----------------------------

Confidence = Literal["low", "medium", "high"]
MAX_TRACE_FILES = 5
MAX_TRACE_FILE_CHARS = 2_000_000
MAX_CHAT_HISTORY = 20


class Suspect(BaseModel):
    """A stage of the agent's pipeline that may explain the problem."""

    stage: str  # a step or phase name taken from the trace
    observation_ids: list[str]  # step ids exactly as shown in the trace digest
    evidence: list[str]  # decision facts or step facts that support it, quoted briefly
    why: str
    confidence: Confidence
    check_next: list[str]  # what to open or look at next, naming the step


class LLMTraceAnalysis(BaseModel):
    """Structured Outputs schema for the trace analysis (no defaults)."""

    summary: str
    suspects: list[Suspect]
    ready_for_phase3: bool
    missing_info: list[str]


class TraceFile(BaseModel):
    name: str = Field(max_length=200)
    content: str = Field(max_length=MAX_TRACE_FILE_CHARS)


class TraceAnalysisRequest(BaseModel):
    traces: list[TraceFile] = Field(min_length=1, max_length=MAX_TRACE_FILES)
    context: str = Field(default="", max_length=5000)


class EvidenceAnalysisRequest(BaseModel):
    """Find the culprit from checklist evidence (pasted text and uploaded text files)."""

    evidence: list[EvidenceItem] = Field(min_length=1, max_length=MAX_EVIDENCE_ITEMS)
    context: str = Field(default="", max_length=5000)


class TraceSummary(BaseModel):
    file: str
    trace_id: str
    session_id: str | None
    name: str
    steps: int
    total_latency_s: float | None
    outcome: str | None


class TraceAnalysis(BaseModel):
    summary: str
    suspects: list[Suspect]
    ready_for_phase3: bool
    missing_info: list[str]
    traces: list[TraceSummary]
    warnings: list[str]
    digest: str  # the masked timeline text; the chat sends it back instead of the traces
    redactions: int
    llm: LLMInfo | None = None


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(max_length=4000)


class TraceChatRequest(BaseModel):
    digest: str = Field(max_length=100_000)
    summary: str = Field(default="", max_length=5000)
    suspects: list[Suspect] = Field(default_factory=list, max_length=10)
    context: str = Field(default="", max_length=5000)
    history: list[ChatTurn] = Field(default_factory=list, max_length=MAX_CHAT_HISTORY)
    message: str = Field(min_length=1, max_length=2000)
    # What the digest is made of: Langfuse traces, or checklist evidence (logs, pasted text).
    source: Literal["traces", "evidence"] = "traces"


class LLMChatReply(BaseModel):
    """Structured Outputs schema for one chat turn (no defaults)."""

    reply: str
    suspects: list[Suspect]  # the current suspects after this turn (unchanged if nothing changed)
    ready_for_phase3: bool
    questions: list[str]


class TraceChatResponse(BaseModel):
    reply: str
    suspects: list[Suspect]
    ready_for_phase3: bool
    questions: list[str]
    warnings: list[str]
    redactions: int
    llm: LLMInfo | None = None


class ConfirmedCulprit(BaseModel):
    """What Phase 3 starts from: the culprit the engineer confirmed in the chat."""

    stage: str
    observation_ids: list[str]
    why: str
    confidence: Confidence
    check_next: list[str]
    session_ids: list[str]
    engineer_notes: list[str]  # the engineer's own messages from the confirmation chat


# --- Phase 3: RCA from the confirmed culprit and the repository code -------------------------

MAX_HINTS_CHARS = 2000


class RCARequest(BaseModel):
    culprit: ConfirmedCulprit
    digest: str = Field(max_length=100_000)  # the masked trace digest from trace analysis
    summary: str = Field(default="", max_length=5000)
    context: str = Field(default="", max_length=5000)
    hints: str = Field(default="", max_length=MAX_HINTS_CHARS)  # files or functions to look at
    allow_code_to_ai: bool = False  # the engineer agreed that code excerpts go to an AI provider
    branch: str = Field(
        default="", max_length=200
    )  # working branch; blank = the setting or default


class CodeCitation(BaseModel):
    repo: str
    path: str
    start_line: int
    end_line: int
    quote: str  # a short exact quote from those lines ("" if none)


class Hypothesis(BaseModel):
    title: str
    explanation: str
    confidence: Confidence
    trace_evidence: list[str]  # facts quoted from the trace, ticket or context
    code: list[CodeCitation]
    commits: list[str]  # commit ids from the commits that were read


class LLMRCA(BaseModel):
    """Structured Outputs schema for the final RCA (no defaults)."""

    summary: str
    root_cause: str
    hypotheses: list[Hypothesis]
    suggested_fix: str
    not_proven: list[str]
    next_checks: list[str]


class CodeAction(BaseModel):
    kind: Literal["read_file", "commits", "find_files"]
    repo: str
    target: str  # a file path, or a name fragment for find_files
    start_line: int  # 0 and 0 mean the whole file
    end_line: int
    why: str


class LLMCodeStep(BaseModel):
    """Structured Outputs schema for one exploration round (no defaults)."""

    enough: bool
    actions: list[CodeAction]


class FileRead(BaseModel):
    repo: str
    path: str
    ref: str
    start_line: int
    end_line: int


class CodeRepos(BaseModel):
    source: Literal["bitbucket", "sample"]
    repos: list[str]
    providers: list[str]  # the AI providers the code may go to, in the order they are tried


class RCAReport(BaseModel):
    summary: str
    root_cause: str
    confidence: Confidence
    hypotheses: list[Hypothesis]
    suggested_fix: str
    not_proven: list[str]
    next_checks: list[str]
    files_read: list[FileRead]
    refs: list[str]  # "repo@branch@sha" for every repo read
    related_pull_requests: list[str]
    warnings: list[str]
    redactions: int
    rounds: int
    llm: list[LLMInfo]  # who answered each AI call
    markdown: str  # the report as Markdown, ready to paste into Jira


# --- Code-grounded ticket brief: the brief written from the working branch's code --------------


class BriefRequest(BaseModel):
    """Optional body of the brief endpoint. No body (or use_code false) is the ticket-only brief."""

    use_code: bool = False
    allow_code_to_ai: bool = False  # the engineer agreed that code excerpts go to an AI provider
    branch: str = Field(default="", max_length=200)  # blank = CODE_BRANCH / REPO_BRANCH_MAP
    hints: str = Field(default="", max_length=MAX_HINTS_CHARS)  # files or functions to look at


class CodeFact(BaseModel):
    statement: str  # what the code does, in simple words
    code: list[CodeCitation]


class LLMEvidenceItem(BaseModel):
    """One evidence request for the code-grounded brief (Structured Outputs: no defaults)."""

    item: str
    why: str
    steps: list[str]
    search_for: list[str]  # literal log messages, step names, ids or keys found in the code
    code: list[CodeCitation]  # where in the code that text is produced


class LLMCodeBrief(BaseModel):
    """Structured Outputs schema for the final code-grounded brief (no defaults)."""

    problem: str
    expected_solution: str
    known_facts: list[str]  # stated in the ticket or comments
    code_facts: list[CodeFact]  # stated by the code, each with citations
    unknowns: list[str]
    evidence_needed: list[LLMEvidenceItem]


class EvidenceRefs(BaseModel):
    """The checked code references of one evidence item (matched to it by `item`)."""

    item: str
    search_for: list[str] = Field(default_factory=list)
    code: list[CodeCitation] = Field(default_factory=list)


class CodeBriefResponse(TicketBriefResponse):
    """What the brief endpoint returns: the brief, which AI wrote it and what it was based on."""

    mode: Literal["ticket_only", "code"] = "ticket_only"
    refs: list[str] = Field(default_factory=list)  # "repo@branch@sha" for every repo read
    files_read: list[FileRead] = Field(default_factory=list)
    code_facts: list[CodeFact] = Field(default_factory=list)
    evidence_refs: list[EvidenceRefs] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    redactions: int = 0
    rounds: int = 0


class BranchChoice(BaseModel):
    name: str
    commit: str  # "" when unknown
    date: str  # "" when unknown


class RepoBranches(BaseModel):
    repo: str
    branches: list[BranchChoice]
    selected: BranchChoice | None = None  # the branch asked for, if this repo has it
    error: str = ""  # why the repo could not be listed


class CodeBranches(BaseModel):
    source: Literal["bitbucket", "sample"]
    default_branch: str  # CODE_BRANCH from the settings ("" = each repo's default branch)
    repos: list[RepoBranches]
