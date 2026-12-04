from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

from rca_agent.agent.evidence_parsing import parse_evidence

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def load(name: str) -> str:
    return (FIXTURES / name).read_text(encoding="utf-8")


def test_detects_cloudwatch_json_rows() -> None:
    p = parse_evidence(load("cloudwatch_rows.json"))
    assert p.format == "cloudwatch_json"
    assert p.line_count == 3 and len(p.timestamps) == 3
    assert p.error_markers == 1


def test_detects_cloudwatch_json_results_shape() -> None:
    p = parse_evidence(load("cloudwatch_results.json"))
    assert p.format == "cloudwatch_json"
    assert p.line_count == 2 and len(p.timestamps) == 2
    assert p.error_markers == 1


def test_detects_cloudwatch_csv() -> None:
    p = parse_evidence(load("cloudwatch.csv"))
    assert p.format == "cloudwatch_csv"
    assert p.line_count == 3 and len(p.timestamps) == 3
    assert p.error_markers == 1


def test_detects_plain_log() -> None:
    p = parse_evidence(load("plain.log"))
    assert p.format == "plain_log"
    assert p.line_count == 3 and len(p.timestamps) == 3
    assert p.error_markers == 1


def test_langfuse_error_observation_counted() -> None:
    p = parse_evidence(load("langfuse_error.json"))
    assert p.format == "langfuse_trace"
    assert p.langfuse_error_observations == 1
    assert p.line_count == 2 and p.timestamps


def test_langfuse_without_errors() -> None:
    p = parse_evidence(load("langfuse_ok.json"))
    assert p.format == "langfuse_trace"
    assert p.langfuse_error_observations == 0 and p.line_count == 2


def test_naive_timestamp_is_utc() -> None:
    p = parse_evidence("2026-12-01 10:15:32.123 INFO x")
    assert p.timestamps == [datetime(2026, 12, 1, 10, 15, 32, 123000, tzinfo=UTC)]


def test_offset_timestamp_converted_to_utc() -> None:
    p = parse_evidence("2026-12-01T10:00:00+05:30 INFO x")
    assert p.timestamps == [datetime(2026, 12, 1, 4, 30, tzinfo=UTC)]


def test_epoch_millis_timestamp() -> None:
    expected = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    ms = int(expected.timestamp() * 1000)
    p = parse_evidence(f"{ms} INFO started\n{ms + 1000} ERROR boom")
    assert p.timestamps[0] == expected and len(p.timestamps) == 2


def test_bom_and_crlf_handled() -> None:
    raw = "﻿" + load("plain.log").replace("\n", "\r\n")
    p = parse_evidence(raw)
    assert p.format == "plain_log"
    assert p.line_count == 3 and len(p.timestamps) == 3


def test_truncated_json_flagged() -> None:
    p = parse_evidence('{"observations": [{"id": "a"')
    assert p.truncated_json is True
    assert p.format == "unknown"


def test_empty_text() -> None:
    p = parse_evidence("")
    assert p.format == "unknown" and p.line_count == 0 and p.timestamps == []


def test_huge_epoch_values_do_not_raise() -> None:
    for raw in (
        '[{"@timestamp": 99999999999999999, "@message": "ERROR boom in production"}]',
        '[{"@timestamp": "1733047200000000000", "@message": "ERROR boom in production"}]',
        '{"observations": [{"timestamp": Infinity, "level": "ERROR"}]}',
    ):
        parse_evidence(raw)  # must not raise


def test_nanosecond_epoch_is_parsed() -> None:
    expected = datetime(2026, 12, 1, 10, 0, tzinfo=UTC)
    ns = int(expected.timestamp()) * 10**9
    p = parse_evidence(f'[{{"@timestamp": "{ns}", "@message": "INFO started"}}]')
    assert p.timestamps == [expected]


def test_deeply_nested_json_does_not_raise() -> None:
    assert parse_evidence("[" * 100_000).truncated_json is True


def test_large_csv_cell_does_not_raise() -> None:
    big = '@timestamp,@message\n2026-12-01 10:15:30,"' + "x" * 200_000 + '"'
    p = parse_evidence(big)
    assert p.format == "cloudwatch_csv" and p.line_count == 1


def test_lambda_runtime_log_is_not_flagged_as_cut_off() -> None:
    p = parse_evidence("[ERROR]\t2026-12-01T10:15:31.123Z\treq-1\tTraceback boom in handler")
    assert p.truncated_json is False
    assert p.format == "plain_log" and p.error_markers == 1


def test_bracketed_timestamp_log_is_not_flagged_as_cut_off() -> None:
    p = parse_evidence(
        "[2026-12-01 10:15:31,123] ERROR boom req-1\n[2026-12-01 10:15:32,000] INFO ok"
    )
    assert p.truncated_json is False
    assert p.format == "plain_log" and len(p.timestamps) == 2 and p.error_markers == 1


def test_ndjson_logs_are_not_flagged_as_cut_off() -> None:
    p = parse_evidence(
        '{"timestamp": "2026-12-01T10:15:31Z", "level": "ERROR", "message": "boom"}\n'
        '{"timestamp": "2026-12-01T10:15:32Z", "level": "INFO", "message": "ok"}'
    )
    assert p.truncated_json is False
    assert p.format == "plain_log" and len(p.timestamps) == 2 and p.error_markers >= 1
