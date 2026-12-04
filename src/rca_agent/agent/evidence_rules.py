"""Rule-based checks on one piece of evidence. These run before (and override) the model."""

from __future__ import annotations

import re
from datetime import UTC, datetime

from rca_agent.agent.evidence_parsing import ParsedEvidence
from rca_agent.models import EvidenceItem, EvidenceStatus, ItemVerdict

MIN_CONTENT_CHARS = 20
_LOG_FORMATS = {"cloudwatch_json", "cloudwatch_csv", "plain_log"}
ID_RELEVANT_FORMATS = _LOG_FORMATS | {"langfuse_trace"}
# Items about logs, traces or requests must cover the incident window and the example id.
# Others (e.g. "recent deploys") legitimately predate the incident: those checks only inform.
_LOGLIKE_NAME = re.compile(r"log|trace|request|error|exception|span|cloudwatch|langfuse", re.I)


def _utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def check_example_id(
    checklist_item: str, example_id: str, text: str, formats: set[str]
) -> tuple[list[str], list[str]]:
    """(findings, problems) for the example id. `text` is everything provided for the item."""
    strict = "langfuse_trace" in formats or bool(_LOGLIKE_NAME.search(checklist_item))
    if example_id.lower() in text.lower():
        return [f"Example id {example_id} appears in the evidence."], []
    if strict:
        return [], [f"The example id {example_id} does not appear anywhere in this item."]
    return [f"The example id {example_id} does not appear (not required here)."], []


def check_item(
    item: EvidenceItem,
    parsed: ParsedEvidence,
    *,
    window_start: datetime | None,
    window_end: datetime | None,
    example_id: str | None,
) -> ItemVerdict:
    findings: list[str] = []
    problems: list[str] = []
    content = item.content.strip()
    strict = parsed.format == "langfuse_trace" or bool(_LOGLIKE_NAME.search(item.checklist_item))

    def verdict(status: EvidenceStatus) -> ItemVerdict:
        return ItemVerdict(
            checklist_item=item.checklist_item,
            status=status,
            detected_format=parsed.format,
            findings=findings,
            problems=problems,
        )

    if not content:
        problems.append("Nothing was provided for this item.")
        return verdict("missing")
    if len(content) < MIN_CONTENT_CHARS:
        problems.append(f"Too short to be useful ({len(content)} characters).")
        return verdict("needs_more")

    if parsed.truncated_json:
        problems.append(
            "The JSON looks cut off (incomplete copy). Export again and paste the whole thing."
        )
    if parsed.format != "unknown":
        findings.append(f"Recognised as {parsed.format} with {parsed.line_count} entries.")
    elif not parsed.truncated_json:
        findings.append(
            "Format not recognised (not CloudWatch, Langfuse or timestamped log lines); "
            "the review will judge it by its content."
        )

    if parsed.format in _LOG_FORMATS and not parsed.timestamps:
        problems.append("No timestamps found, so it cannot be matched to the incident time.")

    if parsed.timestamps and (window_start or window_end):
        start = _utc(window_start) if window_start else None
        end = _utc(window_end) if window_end else None
        inside = [
            t for t in parsed.timestamps if (not start or t >= start) and (not end or t <= end)
        ]
        if inside:
            findings.append(
                f"{len(inside)} of {len(parsed.timestamps)} timestamps fall inside the window."
            )
        else:
            first, last = min(parsed.timestamps), max(parsed.timestamps)
            outside = (
                f"None of the {len(parsed.timestamps)} timestamps fall inside the incident "
                f"window (data covers {first:%Y-%m-%d %H:%M:%S} to {last:%Y-%m-%d %H:%M:%S} UTC)."
            )
            if strict:
                problems.append(outside)
            else:
                findings.append(outside + " That can be fine for this kind of item.")

    if example_id and parsed.format in ID_RELEVANT_FORMATS:
        id_findings, id_problems = check_example_id(
            item.checklist_item, example_id, content, {parsed.format}
        )
        findings.extend(id_findings)
        problems.extend(id_problems)

    if parsed.format in _LOG_FORMATS and parsed.error_markers == 0:
        findings.append("No error-like line found; check the failing request is included.")
    if parsed.format == "langfuse_trace" and parsed.langfuse_error_observations == 0:
        findings.append("No ERROR observation found; make sure this is the failing trace.")

    return verdict("needs_more" if problems else "ok")
