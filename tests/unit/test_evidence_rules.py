from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from rca_agent.agent.evidence_parsing import parse_evidence
from rca_agent.agent.evidence_rules import check_item
from rca_agent.models import EvidenceItem, ItemVerdict

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"
PLAIN = (FIXTURES / "plain.log").read_text(encoding="utf-8")
LANGFUSE_ERR = (FIXTURES / "langfuse_error.json").read_text(encoding="utf-8")
LANGFUSE_OK = (FIXTURES / "langfuse_ok.json").read_text(encoding="utf-8")
CW_ROWS = (FIXTURES / "cloudwatch_rows.json").read_text(encoding="utf-8")


def run(
    content: str,
    *,
    window_start: datetime | None = None,
    window_end: datetime | None = None,
    example_id: str | None = None,
) -> ItemVerdict:
    item = EvidenceItem(checklist_item="Logs", content=content)
    return check_item(
        item,
        parse_evidence(content),
        window_start=window_start,
        window_end=window_end,
        example_id=example_id,
    )


def utc(*args: int) -> datetime:
    return datetime(*args, tzinfo=UTC)


def test_empty_content_is_missing() -> None:
    assert run("   ").status == "missing"


def test_very_short_content_needs_more() -> None:
    v = run("short")
    assert v.status == "needs_more" and v.problems


def test_log_without_timestamps_needs_more() -> None:
    v = run('[{"@message": "ERROR payment failed for the order", "@logStream": "api"}]')
    assert v.status == "needs_more"
    assert any("timestamp" in p.lower() for p in v.problems)


def test_all_timestamps_outside_window_needs_more() -> None:
    v = run(PLAIN, window_start=utc(2026, 12, 2), window_end=utc(2026, 12, 3))
    assert v.status == "needs_more"
    assert any("window" in p.lower() for p in v.problems)


def test_some_timestamps_inside_window_ok() -> None:
    v = run(PLAIN, window_start=utc(2026, 12, 1, 10, 15, 31), window_end=utc(2026, 12, 1, 11))
    assert v.status == "ok"


def test_one_sided_window_start_only() -> None:
    assert run(PLAIN, window_start=utc(2026, 12, 1)).status == "ok"
    assert run(PLAIN, window_start=utc(2026, 12, 5)).status == "needs_more"


def test_naive_window_treated_as_utc() -> None:
    naive_start = datetime(2026, 12, 1, 10, 0)
    naive_end = datetime(2026, 12, 1, 11, 0)
    assert run(PLAIN, window_start=naive_start, window_end=naive_end).status == "ok"


def test_example_id_missing_from_log_needs_more() -> None:
    v = run(PLAIN, example_id="req-999")
    assert v.status == "needs_more"
    assert any("req-999" in p for p in v.problems)


def test_example_id_match_is_case_insensitive() -> None:
    v = run(PLAIN, example_id="REQ-123")
    assert v.status == "ok"
    assert any("REQ-123" in f for f in v.findings)


def test_example_id_ignored_for_unknown_format() -> None:
    v = run("some freeform notes about what happened during the incident", example_id="abc")
    assert v.status == "ok"


def test_log_without_error_lines_is_ok_with_finding() -> None:
    quiet = "2026-12-01T10:15:30Z INFO all good here\n2026-12-01T10:15:31Z INFO still good"
    v = run(quiet)
    assert v.status == "ok"
    assert any("error" in f.lower() for f in v.findings)


def test_langfuse_without_error_is_ok_with_finding() -> None:
    v = run(LANGFUSE_OK)
    assert v.status == "ok"
    assert any("failing trace" in f.lower() for f in v.findings)


def test_langfuse_with_error_has_no_warning() -> None:
    v = run(LANGFUSE_ERR, example_id="trace-abc")
    assert v.status == "ok"
    assert not any("failing trace" in f.lower() for f in v.findings)


def test_truncated_json_needs_more() -> None:
    v = run('{"observations": [{"id": "a", "name": "charge", "level": "ERR')
    assert v.status == "needs_more"
    assert any("cut off" in p.lower() for p in v.problems)


def test_unknown_format_with_text_is_ok_with_finding() -> None:
    v = run("the checkout page showed an error after clicking pay at about ten am")
    assert v.status == "ok" and v.findings


def test_detected_format_reported() -> None:
    assert run(CW_ROWS).detected_format == "cloudwatch_json"
    assert run(LANGFUSE_OK).detected_format == "langfuse_trace"


def test_window_and_id_are_only_findings_for_non_log_items() -> None:
    content = "2026-11-30T09:00:00Z deployed payments-service v1.4.2 by ci-bot"
    item = EvidenceItem(checklist_item="Recent deploys of payments-service", content=content)
    v = check_item(
        item,
        parse_evidence(content),
        window_start=utc(2026, 12, 1, 10),
        window_end=utc(2026, 12, 1, 11),
        example_id="req-123",
    )
    assert v.status == "ok" and v.problems == []
    assert any("window" in f.lower() for f in v.findings)
