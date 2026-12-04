"""Phase 2: check the evidence a user collected against the Phase 1 checklist.

Order of work:
1. Screenshots are read into text by a vision model (through the provider chain).
2. Rule checks (plain Python) run on each pasted text and each uploaded file separately.
3. One AI review through the provider chain (OpenAI, with NVIDIA as fallback; see `rca_agent.llm`).
   The model may only make a verdict stricter, never more lenient than the rules.
"""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass

from openai import AsyncOpenAI

from rca_agent.agent.evidence_parsing import ParsedEvidence, parse_evidence
from rca_agent.agent.evidence_rules import ID_RELEVANT_FORMATS, check_example_id, check_item
from rca_agent.agent.prompts import EVIDENCE_REVIEW_SYSTEM, format_evidence_for_prompt
from rca_agent.agent.redaction import redact
from rca_agent.config import Settings
from rca_agent.llm import AnalysisError, LLMInfo, ProviderChain, build_chain
from rca_agent.llm.chain import NO_PROVIDER_MESSAGE
from rca_agent.models import (
    EvidenceCheck,
    EvidenceCheckRequest,
    EvidenceItem,
    EvidencePart,
    ItemVerdict,
    LLMEvidenceReview,
    Ticket,
)
from rca_agent.textutil import trim_middle

NOTE_MAX_CHARS = 200  # a pasted text shorter than this next to uploaded files may be just a note
IMAGE_NOTE = (
    "Read from an image; the text may be imperfect, and the time-window and example-id "
    "checks do not apply to images."
)


@dataclass
class _Reading:
    """The result of reading one image: text, or why that was not possible."""

    text: str | None
    error: str | None
    info: LLMInfo | None


@dataclass
class _Prepared:
    verdicts: list[ItemVerdict]
    request: EvidenceCheckRequest  # each item flattened into one text, ready for the AI review
    redactions: int
    vision: LLMInfo | None


class EvidenceChecker:
    def __init__(
        self,
        settings: Settings,
        client: AsyncOpenAI | None = None,
        chain: ProviderChain | None = None,
    ) -> None:
        self._settings = settings
        # `client` (an OpenAI client, mainly for tests) becomes a single-provider chain.
        self._chain = chain if chain is not None else build_chain(settings, openai_client=client)

    async def check(self, ticket: Ticket, request: EvidenceCheckRequest) -> EvidenceCheck:
        if not self._chain.configured and not self._settings.dev_mode:
            raise AnalysisError(NO_PROVIDER_MESSAGE)

        prepared = await self._prepare(request)
        verdicts = prepared.verdicts
        follow_ups: list[str] = []
        redactions = prepared.redactions
        ai_reviewed = False
        llm_info: LLMInfo | None = None

        reviewable = [v for v in verdicts if v.status in ("ok", "needs_more")]
        if self._chain.configured and reviewable:
            review, review_redactions, llm_info = await self._review(
                ticket, prepared.request, verdicts
            )
            redactions += review_redactions
            ai_reviewed = True
            by_name = {_norm(v.checklist_item): v for v in verdicts}
            covered: set[int] = set()
            for item in review.items:
                follow_ups.extend(item.follow_ups)  # keep these even if the name is unmatched
                verdict = by_name.get(_norm(item.checklist_item))
                if verdict is None or verdict.status not in ("ok", "needs_more"):
                    continue
                covered.add(id(verdict))
                if item.status == "needs_more":
                    verdict.status = "needs_more"
                    verdict.problems.append(item.reason)
                else:
                    verdict.findings.append(item.reason)
            follow_ups.extend(review.overall_gaps)
            # An item the model said nothing about is not confirmed, so it cannot look ready.
            for verdict in reviewable:
                if id(verdict) not in covered and verdict.status == "ok":
                    verdict.status = "needs_more"
                    verdict.problems.append(
                        "The AI review did not cover this item; run the check again."
                    )

        if not ai_reviewed:
            # Rules cannot verify free text, so without the AI review it is not "ok".
            for verdict in verdicts:
                formats = {f.strip() for f in verdict.detected_format.split(",")}
                if verdict.status == "ok" and "unknown" in formats:
                    verdict.status = "needs_more"
                    verdict.problems.append(
                        "Cannot be verified without the AI review (format not recognised)."
                    )

        # Rule problems always become follow-ups, whether or not the model ran.
        for v in verdicts:
            follow_ups.extend(f"{v.checklist_item}: {p}" for p in v.problems)

        return EvidenceCheck(
            items=verdicts,
            follow_up_questions=list(dict.fromkeys(follow_ups)),
            ready_for_rca=_is_ready(verdicts),
            proceed_warnings=_proceed_warnings(verdicts),
            ai_reviewed=ai_reviewed,
            redactions=redactions,
            summary=_summary(verdicts),
            llm=llm_info,
            vision_llm=prepared.vision,
        )

    async def _prepare(self, request: EvidenceCheckRequest) -> _Prepared:
        """Read images, run the rule checks per file, and flatten each item for the AI review."""
        submitted = {e.checklist_item: e for e in request.evidence}
        readings = await self._read_images(request)

        active = [e for e in request.evidence if not e.skipped and (e.content.strip() or e.parts)]
        item_budget = min(
            self._settings.max_evidence_chars,
            self._settings.max_evidence_total_chars // max(len(active), 1),
        )

        verdicts: list[ItemVerdict] = []
        flat: list[EvidenceItem] = []
        redactions = 0
        for needed in request.brief.evidence_needed:
            item = submitted.get(needed.item) or EvidenceItem(checklist_item=needed.item)
            if item.skipped:
                reason = item.skip_reason or "no reason given"
                verdicts.append(
                    ItemVerdict(
                        checklist_item=needed.item,
                        status="skipped",
                        detected_format="none",
                        findings=[f"Marked as not available: {reason}."],
                        problems=[],
                    )
                )
                continue
            if not item.parts:
                # Plain pasted text only: one rule check on the text, sent to the AI as it is.
                verdicts.append(self._check_text(item, item.content, request))
                flat.append(item)
                continue

            subs: list[tuple[str, ItemVerdict]] = []
            texts: list[tuple[str, str]] = []  # (label, masked text) sent to the review
            searchable: list[str] = []  # everything provided, for the example-id check
            id_formats: set[str] = set()
            for label, kind, part in _sources(item):
                text: str | None
                if kind == "image":
                    assert part is not None
                    reading = readings[id(part)]
                    sub = _image_verdict(item.checklist_item, label, reading)
                    text = reading.text if reading.text and reading.text.strip() else None
                else:
                    text = part.content if part else item.content
                    if not text.strip():
                        sub, text = _empty_file_verdict(item.checklist_item), None
                    else:
                        parsed = parse_evidence(text)
                        if part is None and _is_note(text, parsed):
                            sub = _note_verdict(item.checklist_item)  # context, not evidence
                        else:
                            # The example id is checked once for the whole item, below.
                            sub = self._check_text(item, text, request, parsed, use_id=False)
                            id_formats.add(parsed.format)
                subs.append((label, sub))
                if text is not None:
                    searchable.append(text)
                    masked, count = redact(text)
                    redactions += count
                    texts.append((label, masked))
            merged = _merge(item.checklist_item, subs)
            if request.example_id and id_formats & ID_RELEVANT_FORMATS:
                id_findings, id_problems = check_example_id(
                    item.checklist_item, request.example_id, "\n".join(searchable), id_formats
                )
                merged.findings.extend(id_findings)
                merged.problems.extend(id_problems)
                if id_problems:
                    merged.status = "needs_more"
            verdicts.append(merged)
            # Share the size budget by need: small parts keep their full text.
            overhead = 40 * len(texts)  # the "--- label ---" lines
            shares = _allocate([len(t) for _, t in texts], max(item_budget - overhead, 100))
            sections = [
                f"--- {label} ---\n{trim_middle(text, share)}"
                for (label, text), share in zip(texts, shares, strict=True)
            ]
            flat.append(
                EvidenceItem(checklist_item=item.checklist_item, content="\n\n".join(sections))
            )

        prompt_request = request.model_copy(update={"evidence": flat})
        infos = [r.info for r in readings.values() if r.info is not None]
        vision = next((i for i in infos if i.fallback_used), infos[0] if infos else None)
        return _Prepared(verdicts, prompt_request, redactions, vision)

    async def _read_images(self, request: EvidenceCheckRequest) -> dict[int, _Reading]:
        """Read every image of every non-skipped item (concurrently). Keyed by id(part)."""
        parts = [p for e in request.evidence if not e.skipped for p in e.parts if p.is_image]
        results = await asyncio.gather(*(self._read_image(p) for p in parts))
        return {id(p): r for p, r in zip(parts, results, strict=True)}

    async def _read_image(self, part: EvidencePart) -> _Reading:
        try:
            result = await self._chain.transcribe_image(part.image_b64 or "", part.image_mime or "")
        except AnalysisError as exc:  # no vision provider, all failed, or a refusal
            return _Reading(None, str(exc), None)
        return _Reading(result.parsed, None, result.info)

    def _check_text(
        self,
        item: EvidenceItem,
        text: str,
        request: EvidenceCheckRequest,
        parsed: ParsedEvidence | None = None,
        *,
        use_id: bool = True,
    ) -> ItemVerdict:
        return check_item(
            EvidenceItem(checklist_item=item.checklist_item, content=text),
            parsed or parse_evidence(text),
            window_start=request.window_start,
            window_end=request.window_end,
            example_id=request.example_id if use_id else None,
        )

    async def _review(
        self, ticket: Ticket, request: EvidenceCheckRequest, verdicts: list[ItemVerdict]
    ) -> tuple[LLMEvidenceReview, int, LLMInfo]:
        message, redactions = format_evidence_for_prompt(ticket, request, verdicts, self._settings)
        # The fallback (OpenAI -> NVIDIA) happens inside the chain; see rca_agent.llm.chain.
        result = await self._chain.parse(
            [
                {"role": "system", "content": EVIDENCE_REVIEW_SYSTEM},
                {"role": "user", "content": message},
            ],
            LLMEvidenceReview,
        )
        return result.parsed, redactions, result.info


def _sources(item: EvidenceItem) -> list[tuple[str, str, EvidencePart | None]]:
    """(label, kind, part) for the pasted text and each uploaded file of an item."""
    out: list[tuple[str, str, EvidencePart | None]] = []
    if item.content.strip():
        out.append(("pasted text", "text", None))
    for part in item.parts:
        if part.is_image:
            out.append((f"image: {part.name}", "image", part))
        else:
            out.append((f"file: {part.name}", "text", part))
    return out


def _image_verdict(checklist_item: str, label: str, reading: _Reading) -> ItemVerdict:
    name = label.removeprefix("image: ")
    if reading.error is not None:
        problems = [f"Could not read the image ({reading.error})."]
        status = "needs_more"
    elif not reading.text or not reading.text.strip():
        problems = ["No readable text was found in the image."]
        status = "needs_more"
    else:
        problems = []
        status = "ok"
    return ItemVerdict(
        checklist_item=checklist_item,
        status=status,
        detected_format="image",
        findings=[IMAGE_NOTE] if status == "ok" else [],
        problems=[f"{name}: {p}" if status != "ok" else p for p in problems],
    )


def _is_note(text: str, parsed: ParsedEvidence) -> bool:
    """A short pasted remark such as "see attached": context for the review, not evidence."""
    return len(text.strip()) < NOTE_MAX_CHARS and (
        parsed.format == "unknown" or parsed.line_count < 2
    )


def _note_verdict(checklist_item: str) -> ItemVerdict:
    return ItemVerdict(
        checklist_item=checklist_item,
        status="ok",
        detected_format="none",
        findings=[],
        problems=[],
    )


def _allocate(sizes: list[int], budget: int) -> list[int]:
    """Split `budget` characters over parts: small parts keep their full size, big ones share
    what is left equally."""
    shares = [0] * len(sizes)
    remaining = budget
    order = sorted(range(len(sizes)), key=lambda i: sizes[i])
    for position, index in enumerate(order):
        shares[index] = min(sizes[index], remaining // (len(order) - position))
        remaining -= shares[index]
    return shares


def _empty_file_verdict(checklist_item: str) -> ItemVerdict:
    return ItemVerdict(
        checklist_item=checklist_item,
        status="needs_more",
        detected_format="none",
        findings=[],
        problems=["The file is empty."],
    )


def _merge(checklist_item: str, subs: list[tuple[str, ItemVerdict]]) -> ItemVerdict:
    """One verdict for an item from the verdicts of its pasted text and files."""
    findings: list[str] = []
    problems: list[str] = []
    formats: list[str] = []
    for label, sub in subs:
        name = label.removeprefix("file: ").removeprefix("image: ")
        findings.extend(f if f == IMAGE_NOTE else f"{name}: {f}" for f in sub.findings)
        problems.extend(p if p.startswith(f"{name}:") else f"{name}: {p}" for p in sub.problems)
        if sub.detected_format != "none" and sub.detected_format not in formats:
            formats.append(sub.detected_format)
    all_ok = all(sub.status == "ok" for _, sub in subs)
    return ItemVerdict(
        checklist_item=checklist_item,
        status="ok" if all_ok else "needs_more",
        detected_format=", ".join(formats) or "none",
        findings=findings,
        problems=problems,
    )


def _norm(name: str) -> str:
    """Compare checklist names loosely: the prompt rewrites quotes and brackets in them."""
    return re.sub(r"[\"'<>\s]+", " ", name).strip().lower()


def _is_ready(verdicts: list[ItemVerdict]) -> bool:
    """One usable item is enough to proceed. Gaps lower confidence (see `_proceed_warnings`)."""
    return any(v.status == "ok" for v in verdicts)


def _proceed_warnings(verdicts: list[ItemVerdict]) -> list[str]:
    """What the user proceeds without. Empty when nothing usable exists."""
    if not _is_ready(verdicts):
        return []
    warnings: list[str] = []
    for v in verdicts:
        if v.status == "missing":
            warnings.append(f"Not provided: {v.checklist_item}.")
        elif v.status == "needs_more":
            problem = v.problems[0] if v.problems else "needs more"
            warnings.append(f"Incomplete: {v.checklist_item} ({problem})")
        elif v.status == "skipped":
            warnings.append(f"Skipped: {v.checklist_item}.")
    if warnings:
        warnings.append("Proceeding without these lowers confidence in the root cause.")
    return warnings


def _summary(verdicts: list[ItemVerdict]) -> str:
    def count(status: str) -> int:
        return sum(1 for v in verdicts if v.status == status)

    text = (
        f"{count('ok')} of {len(verdicts)} items ok, {count('needs_more')} need more, "
        f"{count('missing')} missing."
    )
    skipped = [v.checklist_item for v in verdicts if v.status == "skipped"]
    if skipped:
        text += f" Skipped (lowers confidence later): {', '.join(skipped)}."
    return text
