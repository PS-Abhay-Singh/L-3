"""Turn a Langfuse trace export into a compact timeline for root-cause analysis.

The export shape handled: `{"trace": {...}, "observations": [...]}` (also the flat shape, and a
list of those). In the exports seen so far every step has level DEFAULT and no input/output, so the
useful evidence is trace-level: the question, the output, and `trace.metadata` (a JSON *string*
holding the pipeline's decisions). Step names, nesting, order and latency show where time went.

Nothing here knows the stage names of any particular agent: they come from the trace itself.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from rca_agent.agent.redaction import redact

VALUE_CHARS = 300
_NOISE_KEYS = {"resourceAttributes", "scope", "attributes"}
_SECRETISH = ("public_key", "secret", "password", "token", "api_key", "apikey")
_ZERO_SECONDS = 0.002
_MAX_DEPTH = 8


@dataclass
class Step:
    id: str
    parent_id: str | None
    name: str
    type: str
    level: str
    status_message: str | None
    start: datetime | None
    latency_s: float | None
    depth: int = 0


@dataclass
class Timeline:
    trace_id: str
    name: str
    session_id: str | None
    user_id: str | None
    question: str | None
    outcome: str | None
    total_latency_s: float | None
    steps: list[Step]
    facts: dict[str, str] = field(default_factory=dict)  # the pipeline's recorded decisions
    notes: list[str] = field(default_factory=list)  # facts found by rules, not by the AI


def build_timelines(content: str) -> list[Timeline]:
    """One Timeline per trace in the file. Empty list if it is not a Langfuse trace export."""
    try:
        data = json.loads(content.lstrip("﻿"))
    except (ValueError, RecursionError):
        return []
    items = data if isinstance(data, list) else [data]
    timelines: list[Timeline] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        raw_trace = item.get("trace")
        trace: dict[str, Any] = raw_trace if isinstance(raw_trace, dict) else item
        observations = item.get("observations")
        if not isinstance(observations, list):
            observations = trace.get("observations")
        if not isinstance(observations, list):
            continue
        timelines.append(_build(trace, [o for o in observations if isinstance(o, dict)]))
    return timelines


def render_timeline(tl: Timeline, *, max_steps: int, value_chars: int) -> str:
    """Compact text for the AI. Step lines start with `[id]` so suspects can cite them."""
    total = f"{tl.total_latency_s:.1f}s" if tl.total_latency_s is not None else "?"
    lines = [
        f'TRACE {tl.trace_id} "{tl.name}" session={tl.session_id} user={tl.user_id} '
        f"total={total} steps={len(tl.steps)}"
    ]
    if tl.question:
        lines.append(f"Question: {_clip(tl.question, value_chars)}")
    if tl.outcome:
        lines.append(f"Outcome: {_clip(tl.outcome, value_chars)}")
    if tl.facts:
        lines.append("Decision facts (recorded by the pipeline):")
        lines.extend(f"- {k}: {_clip(v, value_chars)}" for k, v in tl.facts.items())
    if tl.notes:
        lines.append("Rule facts:")
        lines.extend(f"- {n}" for n in tl.notes)
    lines.append("Steps (in start order, indented by nesting):")
    # Too many steps: keep the beginning and the end (the final stages matter), cut the middle.
    head = (max_steps + 1) // 2
    tail = max_steps - head
    omitted = max(len(tl.steps) - max_steps, 0)
    shown = tl.steps if not omitted else [*tl.steps[:head], *tl.steps[len(tl.steps) - tail :]]
    for position, step in enumerate(shown):
        if omitted and position == head:
            lines.append(f"({omitted} more steps omitted)")
        latency = f" {step.latency_s:.2f}s" if step.latency_s is not None else ""
        level = f" level={step.level}" if step.level not in ("DEFAULT", "") else ""
        status = f" status={_clip(step.status_message, 100)}" if step.status_message else ""
        lines.append(
            f"{'  ' * step.depth}[{step.id}] {step.name} [{step.type}]{latency}{level}{status}"
        )
    return "\n".join(lines)


# --- building -----------------------------------------------------------------------------


def _build(trace: dict[str, Any], observations: list[dict[str, Any]]) -> Timeline:
    steps = _steps(observations)
    outcome = _outcome(trace.get("output"))
    timeline = Timeline(
        trace_id=str(trace.get("id") or "unknown"),
        name=str(trace.get("name") or ""),
        session_id=_text(trace.get("sessionId")),
        user_id=_text(trace.get("userId")),
        question=_decode_text(trace.get("input")),
        outcome=outcome,
        total_latency_s=_number(trace.get("latency")),
        steps=steps,
        facts=_facts(trace.get("metadata")),
    )
    timeline.notes = _notes(timeline, observations)
    return timeline


def _steps(observations: list[dict[str, Any]]) -> list[Step]:
    steps = [
        Step(
            id=str(o.get("id") or f"step{i}"),
            parent_id=_text(o.get("parentObservationId")),
            name=redact(str(o.get("name") or "(unnamed)"))[0],
            type=str(o.get("type") or "?"),
            level=str(o.get("level") or "DEFAULT").upper(),
            status_message=_masked(_text(o.get("statusMessage"))),
            start=_time(o.get("startTime")),
            latency_s=_latency(o),
        )
        for i, o in enumerate(observations)
    ]
    by_id = {s.id: s for s in steps}
    for step in steps:
        seen = {step.id}
        parent = by_id.get(step.parent_id or "")
        while parent is not None and parent.id not in seen:
            step.depth += 1
            seen.add(parent.id)
            parent = by_id.get(parent.parent_id or "")
    far_future = datetime.max.replace(tzinfo=UTC)
    return sorted(steps, key=lambda s: s.start or far_future)  # stable: keeps input order on ties


def _facts(metadata: Any) -> dict[str, str]:
    data = _json_or_value(metadata)
    facts: dict[str, str] = {}
    if not isinstance(data, dict):
        return facts
    for key, value in data.items():
        if key == "attributes" and isinstance(value, dict):
            for k, v in value.items():
                if str(k).startswith("gate.") and v is not None:
                    facts[str(k)] = _scalar(v)
        elif key not in _NOISE_KEYS:
            _flatten(str(key), value, facts)
    return facts


def _flatten(key: str, value: Any, out: dict[str, str], depth: int = 0) -> None:
    if value is None or any(word in key.lower() for word in _SECRETISH):
        return
    if isinstance(value, dict) and depth < _MAX_DEPTH:
        for k, v in value.items():
            _flatten(f"{key}.{k}", v, out, depth + 1)
        return
    text = _scalar(value)
    if "pk-lf-" in text or "sk-lf-" in text:
        return
    out[key] = text


def _scalar(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    return _clip(text, VALUE_CHARS)


def _outcome(output: Any) -> str | None:
    data = _json_or_value(output)
    if data is None or data == "":
        return None
    if isinstance(data, dict):
        kind = data.get("type") or data.get("stop_reason")
        if kind:
            interrupts = data.get("interrupts")
            ids = [
                str(i.get("id"))
                for i in (interrupts if isinstance(interrupts, list) else [])
                if isinstance(i, dict)
            ]
            return f"{kind}" + (f" ({', '.join(ids)})" if ids else "")
        return _clip(json.dumps(data, ensure_ascii=False), 600)
    return _clip(str(data), 600)


def _notes(tl: Timeline, observations: list[dict[str, Any]]) -> list[str]:
    notes: list[str] = []
    steps = tl.steps

    own: list[tuple[float, Step]] = []
    child_time: dict[str, float] = {}
    for s in steps:
        if s.parent_id and s.latency_s:
            child_time[s.parent_id] = child_time.get(s.parent_id, 0.0) + s.latency_s
    for s in steps:
        if s.latency_s:
            own.append((max(s.latency_s - child_time.get(s.id, 0.0), 0.0), s))
    slow = [(t, s) for t, s in sorted(own, key=lambda x: -x[0])[:5] if t >= 1.0]
    if slow:
        listing = "; ".join(f"{s.name} [{s.id}] {t:.1f}s" for t, s in slow)
        notes.append(f"Slowest steps by their own time (excluding children): {listing}.")

    for name, count in Counter(s.name for s in steps).items():
        if count > 1:
            times = "twice" if count == 2 else f"{count} times"
            notes.append(f"Step '{name}' ran {times}.")

    for s in steps:
        if s.level not in ("DEFAULT", "") or s.status_message:
            detail = f" ({s.status_message})" if s.status_message else ""
            notes.append(f"Step '{s.name}' [{s.id}] has level {s.level}{detail}.")

    zero = [s.name for s in steps if s.latency_s is not None and s.latency_s <= _ZERO_SECONDS]
    if zero:
        shown = ", ".join(dict.fromkeys(zero[:6]))
        notes.append(f"{len(zero)} step(s) took about 0 s: {shown}.")

    if not any(o.get("input") or o.get("output") for o in observations):
        notes.append(
            "This export has no per-step input/output, so what a step received or returned "
            "cannot be seen here; open the step in Langfuse for that."
        )
    if tl.outcome and tl.outcome.startswith("interrupt"):
        notes.append(
            "The trace ends in an interrupt (the agent paused to ask for input). That is a "
            "normal pause, not by itself a failure."
        )
    return notes


# --- small helpers ------------------------------------------------------------------------


def _json_or_value(value: Any) -> Any:
    """Decode a JSON string. Exports sometimes encode twice, so decode up to two levels."""
    for _ in range(2):
        if not isinstance(value, str):
            break
        try:
            value = json.loads(value)
        except (ValueError, RecursionError):
            break
    return value


def _decode_text(value: Any) -> str | None:
    data = _json_or_value(value)
    if data is None or data == "":
        return None
    return data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)


def _text(value: Any) -> str | None:
    return None if value is None or value == "" else str(value)


def _number(value: Any) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _time(value: Any) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _latency(obs: dict[str, Any]) -> float | None:
    latency = _number(obs.get("latency"))
    if latency is not None:
        return latency
    start, end = _time(obs.get("startTime")), _time(obs.get("endTime"))
    return (end - start).total_seconds() if start and end else None


def _masked(text: str | None) -> str | None:
    return None if text is None else redact(text)[0]


def _clip(text: str | None, limit: int) -> str:
    """Mask secrets first, then cut: a key cut in half would no longer be recognised."""
    text = redact(text or "")[0]
    return text if len(text) <= limit else text[: limit - 3] + "..."
