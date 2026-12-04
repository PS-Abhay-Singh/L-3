"""Trace mode: find the most likely culprit stage in Langfuse traces, then talk it through.

Rules build a compact timeline (see `trace_timeline`); the AI (through the OpenAI -> NVIDIA
provider chain) reads it with the ticket and the engineer's context and names suspect stages.
The model may only be stricter than the rules here: it cannot cite a step that is not in the
traces, a suspect without any backing is capped at low confidence, and "ready for Phase 3" needs
at least one backed medium/high suspect.
"""

from __future__ import annotations

import re

from openai import AsyncOpenAI

from rca_agent.agent.grounding import quoted_in
from rca_agent.agent.prompts import (
    EVIDENCE_ANALYSIS_SYSTEM,
    EVIDENCE_CHAT_SYSTEM,
    TRACE_ANALYSIS_SYSTEM,
    TRACE_CHAT_SYSTEM,
    _neutralise,
    format_ticket_for_prompt,
)
from rca_agent.agent.redaction import redact
from rca_agent.agent.trace_timeline import Timeline, build_timelines, render_timeline
from rca_agent.config import Settings
from rca_agent.llm import AnalysisError, ProviderChain, build_chain
from rca_agent.llm.chain import NO_PROVIDER_MESSAGE
from rca_agent.models import (
    EvidenceAnalysisRequest,
    EvidenceItem,
    LLMChatReply,
    LLMTraceAnalysis,
    Suspect,
    Ticket,
    TraceAnalysis,
    TraceAnalysisRequest,
    TraceChatRequest,
    TraceChatResponse,
    TraceSummary,
)
from rca_agent.textutil import trim_middle

_STEP_LIMITS = (150, 80, 40, 20)  # try to keep as many steps as the budget allows
# Only the id that starts a step line counts; type tags like [SPAN] or [REDACTED] do not.
_STEP_ID = re.compile(r"(?m)^ *\[([^\]\s]{1,64})\] ")
MAX_SUSPECTS = 3
MAX_REPLY_CHARS = 4000


class TraceAnalyzer:
    def __init__(
        self,
        settings: Settings,
        client: AsyncOpenAI | None = None,
        chain: ProviderChain | None = None,
    ) -> None:
        self._settings = settings
        self._chain = chain if chain is not None else build_chain(settings, openai_client=client)

    async def analyze(self, ticket: Ticket, request: TraceAnalysisRequest) -> TraceAnalysis:
        if not self._chain.configured:
            raise AnalysisError(NO_PROVIDER_MESSAGE)

        warnings: list[str] = []
        timelines: list[tuple[str, Timeline]] = []
        for file in request.traces:
            found = build_timelines(file.content)
            if not found:
                warnings.append(f"{file.name}: not a Langfuse trace export, ignored.")
            timelines.extend((file.name, tl) for tl in found)
        summaries = [_summary(name, tl) for name, tl in timelines]
        if not timelines:
            return TraceAnalysis(
                summary="No Langfuse trace could be read from the uploaded files.",
                suspects=[],
                ready_for_phase3=False,
                missing_info=["Upload a Langfuse trace export (JSON)."],
                traces=[],
                warnings=warnings,
                digest="",
                redactions=0,
                llm=None,
            )

        digest, _ = redact(self._digest([tl for _, tl in timelines]))
        # Secrets are masked while the timeline is built (before any cutting); count them from the
        # raw files so the number the user sees is right.
        digest_redactions = sum(redact(f.content)[1] for f in request.traces)
        context, context_redactions = redact(request.context)
        message = "\n\n".join(
            [
                "Ticket:\n" + format_ticket_for_prompt(ticket, self._settings),
                _data_block("engineer context", trim_middle(context, 5000) or "(none given)"),
                _data_block("langfuse traces", digest),
            ]
        )
        result = await self._chain.parse(
            [
                {"role": "system", "content": TRACE_ANALYSIS_SYSTEM},
                {"role": "user", "content": message},
            ],
            LLMTraceAnalysis,
        )
        ai = result.parsed
        suspects, check_warnings, ready = _check_suspects(ai.suspects, digest, ai.ready_for_phase3)
        return TraceAnalysis(
            summary=ai.summary,
            suspects=suspects,
            ready_for_phase3=ready,
            missing_info=ai.missing_info,
            traces=summaries,
            warnings=warnings + check_warnings,
            digest=digest,
            redactions=digest_redactions + context_redactions,
            llm=result.info,
        )

    async def analyze_evidence(
        self, ticket: Ticket, request: EvidenceAnalysisRequest
    ) -> TraceAnalysis:
        """Name suspect stages from checklist evidence, the same way as from Langfuse traces."""
        if not self._chain.configured:
            raise AnalysisError(NO_PROVIDER_MESSAGE)
        digest, redactions, warnings = self._evidence_digest(request.evidence)
        if not digest:
            return TraceAnalysis(
                summary="No text evidence could be read, so no culprit can be named yet.",
                suspects=[],
                ready_for_phase3=False,
                missing_info=["Add pasted text or a text file for at least one checklist item."],
                traces=[],
                warnings=warnings,
                digest="",
                redactions=0,
                llm=None,
            )
        context, context_redactions = redact(request.context)
        message = "\n\n".join(
            [
                "Ticket:\n" + format_ticket_for_prompt(ticket, self._settings),
                _data_block("engineer context", trim_middle(context, 5000) or "(none given)"),
                _data_block("collected evidence", digest),
            ]
        )
        result = await self._chain.parse(
            [
                {"role": "system", "content": EVIDENCE_ANALYSIS_SYSTEM},
                {"role": "user", "content": message},
            ],
            LLMTraceAnalysis,
        )
        ai = result.parsed
        suspects, check_warnings, ready = _check_suspects(ai.suspects, digest, ai.ready_for_phase3)
        return TraceAnalysis(
            summary=ai.summary,
            suspects=suspects,
            ready_for_phase3=ready,
            missing_info=ai.missing_info,
            traces=[],
            warnings=warnings + check_warnings,
            digest=digest,
            redactions=redactions + context_redactions,
            llm=result.info,
        )

    def _evidence_digest(self, items: list[EvidenceItem]) -> tuple[str, int, list[str]]:
        """The text of the evidence, masked, grouped by checklist item and cut to the budget."""
        usable: list[tuple[str, str]] = []
        images = 0
        for item in items:
            if item.skipped:
                continue
            pieces = [item.content] if item.content.strip() else []
            for part in item.parts:
                if part.is_image:
                    images += 1
                elif part.content.strip():
                    pieces.append(f"--- file: {part.name} ---\n{part.content}")
            if pieces:
                usable.append((item.checklist_item, "\n".join(pieces)))
        warnings = (
            [f"Screenshots ({images}) are not used to find the culprit; only text is read."]
            if images
            else []
        )
        if not usable:
            return "", 0, warnings
        share = max(self._settings.max_trace_chars // len(usable), 500)
        blocks: list[str] = []
        redactions = 0
        for name, text in usable:
            masked, count = redact(text)  # masked before cutting, so a cut cannot leave a secret
            title, title_count = redact(name)
            redactions += count + title_count
            blocks.append(f"## {title}\n{trim_middle(masked, share)}")
        return "\n\n".join(blocks), redactions, warnings

    async def chat(self, ticket: Ticket, request: TraceChatRequest) -> TraceChatResponse:
        if not self._chain.configured:
            raise AnalysisError(NO_PROVIDER_MESSAGE)

        redactions = 0
        lines: list[str] = []
        for turn in request.history:
            text, count = redact(turn.content)
            redactions += count
            lines.append(f"{'Engineer' if turn.role == 'user' else 'Assistant'}: {text}")
        question, count = redact(request.message)
        redactions += count
        context, count = redact(request.context)
        redactions += count
        # The client sends the digest, summary and suspects back, so mask them again here.
        digest, count = redact(request.digest)
        redactions += count
        summary, count = redact(request.summary)
        redactions += count
        suspects_text, count = redact(
            "\n".join(
                f"- {s.stage} (confidence {s.confidence}; "
                f"steps {', '.join(s.observation_ids) or 'none'}): {s.why}"
                f" | evidence: {'; '.join(s.evidence) or 'none'}"
                f" | look next: {'; '.join(s.check_next) or 'none'}"
                for s in request.suspects
            )
        )
        redactions += count
        from_evidence = request.source == "evidence"
        source_label = "collected evidence" if from_evidence else "langfuse traces"
        message = "\n\n".join(
            [
                "Ticket:\n" + format_ticket_for_prompt(ticket, self._settings),
                _data_block("engineer context", context or "(none given)"),
                _data_block(source_label, digest),
                _data_block(
                    "earlier analysis",
                    f"Summary: {summary}\nCurrent suspects:\n{suspects_text or '(none)'}",
                ),
                "Conversation so far:\n" + ("\n".join(lines) or "(none)"),
                _neutralise(f"New message from the engineer: {question}"),
            ]
        )
        result = await self._chain.parse(
            [
                {
                    "role": "system",
                    "content": EVIDENCE_CHAT_SYSTEM if from_evidence else TRACE_CHAT_SYSTEM,
                },
                {"role": "user", "content": message},
            ],
            LLMChatReply,
        )
        ai = result.parsed
        suspects, warnings, ready = _check_suspects(ai.suspects, digest, ai.ready_for_phase3)
        return TraceChatResponse(
            # capped so the reply can always be sent back as history (ChatTurn allows 4000)
            reply=trim_middle(ai.reply, MAX_REPLY_CHARS),
            suspects=suspects,
            ready_for_phase3=ready,
            questions=ai.questions,
            warnings=warnings,
            redactions=redactions,
            llm=result.info,
        )

    def _digest(self, timelines: list[Timeline]) -> str:
        """The timelines as text within `max_trace_chars`, keeping the start and end of each."""
        budget = self._settings.max_trace_chars
        limits = [n for n in _STEP_LIMITS if n <= self._settings.max_trace_steps] or [20]
        text = ""
        for steps in limits:
            text = "\n\n".join(
                render_timeline(tl, max_steps=steps, value_chars=200) for tl in timelines
            )
            if len(text) <= budget:
                return text
        return trim_middle(text, budget)


def _data_block(kind: str, text: str) -> str:
    # `_neutralise` stops pasted text from closing the tag and escaping the data block.
    return f'<evidence kind="{kind}">\n{_neutralise(text)}\n</evidence>'


def _is_grounded(evidence: list[str], digest: str) -> bool:
    """True if some evidence the model quotes really appears in the digest."""
    return any(quoted_in(e, digest) for e in evidence)


def _check_suspects(
    suspects: list[Suspect], digest: str, ai_ready: bool
) -> tuple[list[Suspect], list[str], bool]:
    """Keep the model honest: drop invented step ids, cap unbacked suspects at low confidence.

    A suspect is backed by a real step id from the digest, or by evidence quoted from it.
    """
    known_ids = set(_STEP_ID.findall(digest))
    checked: list[Suspect] = []
    dropped = capped = 0
    for s in suspects[:MAX_SUSPECTS]:
        valid = [i for i in s.observation_ids if i in known_ids]
        dropped += len(s.observation_ids) - len(valid)
        confidence = s.confidence
        if not valid and not _is_grounded(s.evidence, digest) and confidence != "low":
            confidence, capped = "low", capped + 1
        checked.append(s.model_copy(update={"observation_ids": valid, "confidence": confidence}))
    warnings: list[str] = []
    if dropped:
        warnings.append(f"{dropped} cited step id(s) were not in the traces and were removed.")
    if capped:
        warnings.append(
            f"{capped} suspect(s) had no supporting step or evidence; set to low confidence."
        )
    ready = ai_ready and any(s.confidence in ("medium", "high") for s in checked)
    return checked, warnings, ready


def _summary(file_name: str, tl: Timeline) -> TraceSummary:
    return TraceSummary(
        file=file_name,
        trace_id=tl.trace_id,
        session_id=tl.session_id,
        name=tl.name,
        steps=len(tl.steps),
        total_latency_s=tl.total_latency_s,
        outcome=tl.outcome,
    )
