from __future__ import annotations

import json
from pathlib import Path

from rca_agent.agent.trace_timeline import build_timelines, render_timeline

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "langfuse_pipeline.json"
RAW = FIXTURE.read_text(encoding="utf-8")


def one() -> object:
    timelines = build_timelines(RAW)
    assert len(timelines) == 1
    return timelines[0]


def test_reads_trace_level_fields_and_decodes_json_strings() -> None:
    tl = build_timelines(RAW)[0]
    assert tl.trace_id == "7c67cc6ba40889f5359ce396f2000f49"
    assert tl.session_id == "stage-session-12302" and tl.user_id == "5357"
    assert tl.question == "Acme store-level sales over the last 6 quarters"
    assert tl.outcome is not None and tl.outcome.startswith("interrupt")
    assert tl.total_latency_s == 40.0


def test_decision_facts_come_from_the_metadata_json_string() -> None:
    facts = build_timelines(RAW)[0].facts
    assert facts["fact_request_rag_required"] == "true"
    assert facts["entity_resolution_candidate_ids"] == '["10417", "10417", "10417"]'
    assert facts["gate.outcome"] == "interrupt"  # taken from `attributes`
    assert "fact_request_final.company_ids" in facts
    # noise and key-like values stay out
    assert not any("resourceAttributes" in k or "scope" in k or "public_key" in k for k in facts)
    assert "pk-lf" not in json.dumps(facts)
    assert not any(v == "null" for v in facts.values())


def test_steps_have_depth_order_and_latency() -> None:
    steps = build_timelines(RAW)[0].steps
    by_name = {s.name: s for s in steps if s.name != "chat"}
    assert by_name["rag_pipeline_gate"].depth == 0
    assert by_name["LangGraph"].depth == 1 and by_name["retrieve_chunks"].depth == 2
    assert [s.name for s in steps][:3] == [
        "rag_pipeline_gate",
        "gate.company_resolution",
        "rag_pipeline_gate_resume",
    ]
    assert by_name["retrieve_chunks"].latency_s == 12.5


def test_rule_facts_point_at_the_interesting_steps() -> None:
    notes = " ".join(build_timelines(RAW)[0].notes)
    assert "chat" in notes and "twice" in notes.lower()  # repeated step name
    assert "resolve_recency" in notes and "WARNING" in notes  # non-default level
    assert "no per-step input" in notes.lower()  # this export has no step input/output
    assert "interrupt" in notes.lower()
    assert "slowest" in notes.lower() and "retrieve_chunks" in notes


def test_render_is_compact_and_cites_step_ids() -> None:
    text = render_timeline(build_timelines(RAW)[0], max_steps=50, value_chars=200)
    assert "[aaaaaaaaaaaaaaa6] retrieve_chunks [CHAIN] 12.50s" in text
    assert "Question: Acme store-level sales" in text
    assert "entity_resolution_candidate_ids" in text
    assert "pk-lf" not in text and len(text) < 6000


def test_render_caps_the_number_of_steps() -> None:
    text = render_timeline(build_timelines(RAW)[0], max_steps=3, value_chars=200)
    assert "more steps omitted" in text
    assert "[aaaaaaaaaaaaaaa5] prepare_input [CHAIN]" not in text  # a middle step is cut
    assert "[aaaaaaaaaaaaaaa9] resolve_recency [CHAIN]" in text  # the last step is kept


def test_other_shapes_and_non_traces() -> None:
    raw = json.loads(RAW)
    flat = {**raw["trace"], "observations": raw["observations"]}
    assert len(build_timelines(json.dumps(flat))) == 1
    assert len(build_timelines(json.dumps([raw, raw]))) == 2
    assert build_timelines("not json at all") == []
    assert build_timelines('{"hello": "world"}') == []
    assert build_timelines("﻿" + RAW)[0].session_id == "stage-session-12302"


def test_tolerates_missing_and_odd_fields() -> None:
    odd = {
        "trace": {"id": "t", "metadata": {"a": {"b": 1}}, "output": "plain text answer"},
        "observations": [
            {"id": "x1", "name": "a", "parentObservationId": "x2"},  # parent cycle
            {"id": "x2", "name": "b", "parentObservationId": "x1"},
            {"id": "x3", "name": "c", "startTime": "garbage", "latency": "oops"},
            "not a dict",
        ],
    }
    tl = build_timelines(json.dumps(odd))[0]
    assert tl.facts["a.b"] == "1" and tl.outcome == "plain text answer"
    assert {s.name for s in tl.steps} == {"a", "b", "c"}
    render_timeline(tl, max_steps=10, value_chars=50)  # must not raise


def test_output_that_is_json_encoded_twice_is_still_understood() -> None:
    inner = {"type": "interrupt", "interrupts": [{"id": "early-company-selection-1"}]}
    raw = {"trace": {"id": "t", "output": json.dumps(json.dumps(inner))}, "observations": []}
    tl = build_timelines(json.dumps(raw))[0]
    assert tl.outcome == "interrupt (early-company-selection-1)"
    assert any("interrupt" in n for n in tl.notes)
