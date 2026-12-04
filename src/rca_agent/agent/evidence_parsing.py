"""Recognise the evidence formats we expect (CloudWatch, Langfuse, plain logs) and pull out the
facts the rule checks need. Pure Python, no model calls, never raises on odd input."""

from __future__ import annotations

import csv
import io
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal

# Evidence is capped at 1M characters; the csv default (131072) is too small for a big stack trace.
csv.field_size_limit(2_000_000)

EvidenceFormat = Literal[
    "langfuse_trace", "cloudwatch_json", "cloudwatch_csv", "plain_log", "unknown"
]


@dataclass
class ParsedEvidence:
    format: EvidenceFormat
    line_count: int = 0  # lines, rows or Langfuse observations
    timestamps: list[datetime] = field(default_factory=list)  # tz-aware, UTC
    error_markers: int = 0  # lines/rows that look like errors
    langfuse_error_observations: int = 0
    truncated_json: bool = False


_ISO_TS = re.compile(r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?")
_EPOCH_MS_PREFIX = re.compile(r"^\s*(1[5-9]\d{11})\b")
_ERROR_MARKER = re.compile(
    r"\b(?:ERROR|CRITICAL|FATAL|Exception|Traceback)\b"
    r"|\b(?:status|http)\b\D{0,12}\b5\d\d\b",
    re.IGNORECASE,
)
_ERROR_LEVELS = {"ERROR", "CRITICAL"}
_TS_KEYS = {"@timestamp", "timestamp", "time", "starttime", "endtime", "ts"}


def parse_evidence(content: str) -> ParsedEvidence:
    text = content.lstrip("﻿").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return ParsedEvidence(format="unknown")

    if text[0] in "{[":
        try:
            data = json.loads(text)
        except (ValueError, RecursionError):
            if _looks_cut_off(text):
                return ParsedEvidence(
                    format="unknown",
                    line_count=_count_lines(text),
                    timestamps=_text_timestamps(text),
                    truncated_json=True,
                )
            # Not JSON after all: logs that start with a bracket, or one JSON object per line.
        else:
            parsed = _parse_json(data)
            if parsed is not None:
                return parsed

    first = text.split("\n", 1)[0]
    if "," in first and ("@timestamp" in first or "@message" in first):
        return _parse_csv(text)

    return _parse_text(text)


def _count_lines(text: str) -> int:
    return sum(1 for ln in text.split("\n") if ln.strip())


def _to_utc(value: datetime) -> datetime:
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _looks_cut_off(text: str) -> bool:
    """True if brackets or a string are still open at the end (an incomplete copy)."""
    depth = 0
    in_string = False
    escaped = False
    for ch in text:
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
        elif ch == '"':
            in_string = True
        elif ch in "{[":
            depth += 1
        elif ch in "}]":
            depth -= 1
    return in_string or depth > 0


def _from_epoch(value: float) -> datetime | None:
    """Epoch seconds, milliseconds, microseconds or nanoseconds, told apart by magnitude."""
    if value > 1e17:
        seconds = value / 1e9
    elif value > 1e14:
        seconds = value / 1e6
    elif value > 1e11:
        seconds = value / 1e3
    elif value > 1e8:
        seconds = value
    else:
        return None
    try:
        return datetime.fromtimestamp(seconds, UTC)
    except (OverflowError, OSError, ValueError):
        return None


def _parse_ts(value: object) -> datetime | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, int | float):
        return _from_epoch(value)
    if isinstance(value, str):
        match = _ISO_TS.search(value)
        if match:
            raw = match.group(0).replace(",", ".")
            raw = raw[:-1] + "+00:00" if raw.endswith("Z") else raw
            try:
                return _to_utc(datetime.fromisoformat(raw))
            except ValueError:
                return None
        digits = value.strip()
        if digits.isdigit() and len(digits) <= 20:
            return _from_epoch(int(digits))
    return None


def _text_timestamps(text: str) -> list[datetime]:
    out: list[datetime] = []
    for line in text.split("\n"):
        epoch = _EPOCH_MS_PREFIX.match(line)
        if epoch:
            ts = _parse_ts(int(epoch.group(1)))
        else:
            m = _ISO_TS.search(line)
            ts = _parse_ts(m.group(0)) if m else None
        if ts:
            out.append(ts)
    return out


def _parse_text(text: str) -> ParsedEvidence:
    lines = [ln for ln in text.split("\n") if ln.strip()]
    timestamps = _text_timestamps(text)
    return ParsedEvidence(
        format="plain_log" if timestamps else "unknown",
        line_count=len(lines),
        timestamps=timestamps,
        error_markers=sum(1 for ln in lines if _ERROR_MARKER.search(ln)),
    )


def _parse_csv(text: str) -> ParsedEvidence:
    try:
        rows = list(csv.DictReader(io.StringIO(text)))
    except csv.Error:
        return _parse_text(text)
    return _from_cloudwatch_rows(rows, "cloudwatch_csv")


def _from_cloudwatch_rows(rows: list[dict[str, Any]], fmt: EvidenceFormat) -> ParsedEvidence:
    timestamps: list[datetime] = []
    errors = 0
    for row in rows:
        ts = _parse_ts(row.get("@timestamp"))
        if ts:
            timestamps.append(ts)
        if _ERROR_MARKER.search(str(row.get("@message", ""))):
            errors += 1
    return ParsedEvidence(
        format=fmt, line_count=len(rows), timestamps=timestamps, error_markers=errors
    )


def _parse_json(data: Any) -> ParsedEvidence | None:
    # CloudWatch Logs Insights API shape: {"results": [[{"field":..., "value":...}, ...], ...]}
    if isinstance(data, dict) and isinstance(data.get("results"), list):
        rows = [
            {str(c.get("field")): c.get("value") for c in row if isinstance(c, dict)}
            for row in data["results"]
            if isinstance(row, list)
        ]
        return _from_cloudwatch_rows(rows, "cloudwatch_json")

    if isinstance(data, list) and data and all(isinstance(r, dict) for r in data):
        if any("@message" in r or "@timestamp" in r for r in data):
            return _from_cloudwatch_rows(data, "cloudwatch_json")

    observations = _langfuse_observations(data)
    if observations is not None:
        return _from_langfuse(data, observations)
    return None


def _langfuse_observations(data: Any) -> list[dict[str, Any]] | None:
    candidates = data if isinstance(data, list) else [data]
    found: list[dict[str, Any]] = []
    matched = False
    for item in candidates:
        if not isinstance(item, dict):
            continue
        for holder in (item, item.get("trace"), item.get("data")):
            if isinstance(holder, dict) and isinstance(holder.get("observations"), list):
                matched = True
                found.extend(o for o in holder["observations"] if isinstance(o, dict))
                break
    return found if matched else None


def _from_langfuse(data: Any, observations: list[dict[str, Any]]) -> ParsedEvidence:
    timestamps: list[datetime] = []

    def collect(obj: dict[str, Any]) -> None:
        for key, value in obj.items():
            if key.lower() in _TS_KEYS:
                ts = _parse_ts(value)
                if ts:
                    timestamps.append(ts)

    for top in data if isinstance(data, list) else [data]:
        if isinstance(top, dict):
            collect(top)
    for obs in observations:
        collect(obs)

    errors = sum(
        1
        for o in observations
        if str(o.get("level", "")).upper() in _ERROR_LEVELS or o.get("statusMessage")
    )
    return ParsedEvidence(
        format="langfuse_trace",
        line_count=len(observations),
        timestamps=timestamps,
        error_markers=errors,
        langfuse_error_observations=errors,
    )
