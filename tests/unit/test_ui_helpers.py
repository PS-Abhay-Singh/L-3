from __future__ import annotations

import base64

import pytest

from rca_agent.ui.helpers import (
    collect_evidence,
    decode_upload,
    llm_caption,
    parse_window_text,
    upload_to_part,
)


def test_decode_upload_strips_bom_and_replaces_invalid_bytes() -> None:
    assert decode_upload(b"\xef\xbb\xbfhello \xff world") == "hello � world"


def test_decode_upload_keeps_normal_utf8() -> None:
    assert decode_upload("café ✓".encode()) == "café ✓"


def test_parse_window_text_blank_gives_none() -> None:
    assert parse_window_text("") is None
    assert parse_window_text("   ") is None


def test_parse_window_text_valid_is_utc_iso() -> None:
    assert parse_window_text("2026-12-01 10:00") == "2026-12-01T10:00:00Z"
    assert parse_window_text(" 2026-12-01 10:05 ") == "2026-12-01T10:05:00Z"


def test_parse_window_text_invalid_names_expected_format() -> None:
    with pytest.raises(ValueError, match="YYYY-MM-DD HH:MM"):
        parse_window_text("yesterday")


def test_shorten_truncates_long_text() -> None:
    from rca_agent.ui.helpers import shorten

    assert shorten("short", 10) == "short"
    out = shorten("x" * 1000, 50)
    assert len(out) <= 60 and out.endswith("...")


def _info(
    provider: str, *, fallback_reason: str | None = None, attempts: list | None = None
) -> dict:
    return {
        "provider": provider,
        "fallback_used": fallback_reason is not None,
        "fallback_reason": fallback_reason,
        "attempts": attempts or [],
    }


def test_llm_caption_variants() -> None:
    assert llm_caption(_info("openai")) == ("info", "Answered by OpenAI")
    assert llm_caption(_info("nvidia")) == ("info", "Answered by NVIDIA")
    assert llm_caption(_info("canned")) == (
        "info",
        "Using a canned sample answer (no AI key set)",
    )
    fallback = _info(
        "nvidia",
        fallback_reason="openai failed (rate limit)",
        attempts=[
            {"provider": "openai", "ok": False, "error": "rate limit"},
            {"provider": "nvidia", "ok": True, "error": None},
        ],
    )
    assert llm_caption(fallback) == (
        "warning",
        "OpenAI failed (rate limit): answered by the NVIDIA fallback",
    )
    assert llm_caption(None) is None


PNG_BYTES = b"\x89PNG\r\n\x1a\n" + b"0" * 10
JPEG_BYTES = b"\xff\xd8\xff" + b"0" * 10


def test_upload_to_part_reads_text_files() -> None:
    part = upload_to_part("trace.json", b'{"a": 1}')
    assert part == {"name": "trace.json", "content": '{"a": 1}'}


@pytest.mark.parametrize(
    ("name", "data", "mime"),
    [
        ("shot.png", PNG_BYTES, "image/png"),
        ("SHOT.JPG", JPEG_BYTES, "image/jpeg"),
        ("shot.jpeg", JPEG_BYTES, "image/jpeg"),
    ],
)
def test_upload_to_part_encodes_images(name: str, data: bytes, mime: str) -> None:
    part = upload_to_part(name, data)
    assert part["name"] == name and part["image_mime"] == mime
    assert base64.b64decode(part["image_b64"]) == data
    assert "content" not in part


def test_upload_to_part_rejects_big_or_fake_images() -> None:
    with pytest.raises(ValueError, match="5 MB"):
        upload_to_part("big.png", PNG_BYTES + b"0" * 5_000_000)
    with pytest.raises(ValueError, match="not a valid PNG"):
        upload_to_part("fake.png", b"just text")
    with pytest.raises(ValueError, match="not a valid JPEG"):
        upload_to_part("fake.jpg", PNG_BYTES)


def test_llm_caption_can_name_the_task() -> None:
    assert llm_caption(_info("openai"), task="images read") == ("info", "Images read by OpenAI")
    fallback = _info(
        "nvidia",
        fallback_reason="openai failed (timeout)",
        attempts=[
            {"provider": "openai", "ok": False, "error": "timeout"},
            {"provider": "nvidia", "ok": True, "error": None},
        ],
    )
    assert llm_caption(fallback, task="images read") == (
        "warning",
        "OpenAI failed (timeout): images read by the NVIDIA fallback",
    )


class FakeUpload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


BRIEF = {"evidence_needed": [{"item": "Traces"}, {"item": "Shot"}]}


def test_collect_evidence_sends_several_files_and_a_screenshot_as_parts() -> None:
    state = {
        "file_K_0": [FakeUpload("t1.json", b'{"a": 1}'), FakeUpload("t2.json", b'{"b": 2}')],
        "file_K_1": [FakeUpload("shot.png", PNG_BYTES)],
    }
    first, second = collect_evidence(state, "K", BRIEF)
    assert first["content"] == "" and first["source"] == "uploaded:2 file(s)"
    assert [p["name"] for p in first["parts"]] == ["t1.json", "t2.json"]
    assert second["parts"][0]["image_mime"] == "image/png"


def test_collect_evidence_keeps_old_shapes() -> None:
    state = {"text_K_0": "pasted log", "skip_K_1": True, "skip_reason_K_1": " none "}
    first, second = collect_evidence(state, "K", BRIEF)
    assert first["content"] == "pasted log" and first["parts"] == [] and first["source"] == "pasted"
    assert second["skipped"] is True and second["skip_reason"] == "none"
    assert collect_evidence({}, "K", BRIEF) == []  # nothing added: items are simply missing


def test_collect_evidence_limits() -> None:
    too_many = {"file_K_0": [FakeUpload(f"s{n}.png", PNG_BYTES) for n in range(6)]}
    with pytest.raises(ValueError, match="At most 5 images"):
        collect_evidence(too_many, "K", BRIEF)
    with pytest.raises(ValueError, match="1 MB"):
        collect_evidence(
            {"text_K_0": "x" * 600_000, "file_K_0": [FakeUpload("a.log", b"y" * 600_000)]},
            "K",
            BRIEF,
        )


# --- trace mode ---------------------------------------------------------------------------


class _Upload:
    def __init__(self, name: str, data: bytes) -> None:
        self.name = name
        self._data = data

    def getvalue(self) -> bytes:
        return self._data


SUSPECT = {
    "stage": "company resolution",
    "observation_ids": ["aaaaaaaaaaaaaaa2"],
    "evidence": ["candidate ids all 10417"],
    "why": "one id repeated",
    "confidence": "medium",
    "check_next": ["Open gate.company_resolution"],
}


def test_build_trace_request_reads_files_and_context() -> None:
    from rca_agent.ui.helpers import build_trace_request

    state = {
        "trace_files_K": [_Upload("a.json", b"\xef\xbb\xbf{}"), _Upload("b.json", b"[]")],
        "trace_ctx_K": "  ticket says wrong company  ",
    }
    assert build_trace_request(state, "K") == {
        "traces": [{"name": "a.json", "content": "{}"}, {"name": "b.json", "content": "[]"}],
        "context": "ticket says wrong company",
    }


@pytest.mark.parametrize(
    ("state", "message"),
    [
        ({}, "Upload at least one"),
        ({"trace_files_K": [_Upload(f"{i}.json", b"{}") for i in range(6)]}, "At most 5"),
        (
            {"trace_files_K": [_Upload("a.json", b"{}")], "trace_ctx_K": "x" * 5001},
            "5000 characters",
        ),
        ({"trace_files_K": [_Upload("big.json", b"x" * 2_000_001)]}, "'big.json' is larger"),
        ({"trace_files_K": [_Upload("shot.png", b"\x89PNG")]}, "JSON"),
    ],
)
def test_build_trace_request_rejects_bad_input(state: dict, message: str) -> None:
    from rca_agent.ui.helpers import build_trace_request

    with pytest.raises(ValueError, match=message):
        build_trace_request(state, "K")


def test_build_chat_request_sends_only_role_content_and_the_last_20_turns() -> None:
    from rca_agent.ui.helpers import build_chat_request

    turns = [
        {"role": "user" if i % 2 == 0 else "assistant", "content": f"m{i}", "llm": {"x": 1}}
        for i in range(30)
    ]
    body = build_chat_request(
        digest="D", summary="S", suspects=[SUSPECT], context="C", turns=turns, message=" hi "
    )
    assert body["message"] == "hi" and body["digest"] == "D" and body["context"] == "C"
    assert len(body["history"]) == 20 and body["history"][-1] == {
        "role": "assistant",
        "content": "m29",
    }
    assert all(set(t) == {"role", "content"} for t in body["history"])


def test_build_chat_request_rejects_empty_and_long_messages() -> None:
    from rca_agent.ui.helpers import build_chat_request

    args = {"digest": "D", "summary": "", "suspects": [], "context": "", "turns": []}
    with pytest.raises(ValueError, match="empty"):
        build_chat_request(**args, message="   ")
    with pytest.raises(ValueError, match="2000"):
        build_chat_request(**args, message="x" * 2001)


def test_build_confirmed_culprit_keeps_the_engineers_words_and_sessions() -> None:
    from rca_agent.ui.helpers import build_confirmed_culprit

    traces = [
        {"session_id": "s1"},
        {"session_id": "s1"},
        {"session_id": None},
        {"session_id": "s2"},
    ]
    turns = [
        {"role": "user", "content": "is it the planner?"},
        {"role": "assistant", "content": "probably not"},
        {"role": "user", "content": "no, company resolution"},
    ]
    out = build_confirmed_culprit(SUSPECT, traces, turns)
    assert out == {
        "stage": "company resolution",
        "observation_ids": ["aaaaaaaaaaaaaaa2"],
        "why": "one id repeated",
        "confidence": "medium",
        "check_next": ["Open gate.company_resolution"],
        "session_ids": ["s1", "s2"],
        "engineer_notes": ["is it the planner?", "no, company resolution"],
    }


def test_confirmed_culprit_matches_the_api_model() -> None:
    from rca_agent.models import ConfirmedCulprit
    from rca_agent.ui.helpers import build_confirmed_culprit

    ConfirmedCulprit(**build_confirmed_culprit(SUSPECT, [], []))


# --- Phase 3: the RCA request ---------------------------------------------------------------

CULPRIT = {
    "stage": "company resolution",
    "observation_ids": ["aaaaaaaaaaaaaaa2"],
    "why": "one id repeated",
    "confidence": "medium",
    "check_next": [],
    "session_ids": ["s1"],
    "engineer_notes": [],
}


def rca_state(**overrides: object) -> dict:  # type: ignore[type-arg]
    state: dict = {  # type: ignore[type-arg]
        "confirmed_culprit": CULPRIT,
        "trace_analysis": {"digest": "TRACE 7c67 ...", "summary": "Company resolution is wrong."},
        "trace_context": "Acme store sales",
        "rca_hints_AI-1": "  look at gates/company_resolution.py  ",
        "rca_consent_AI-1": True,
    }
    state.update(overrides)
    return state


def test_build_rca_request_collects_the_culprit_digest_hints_and_consent() -> None:
    from rca_agent.ui.helpers import build_rca_request

    body = build_rca_request(rca_state(), "AI-1")
    assert body == {
        "culprit": CULPRIT,
        "digest": "TRACE 7c67 ...",
        "summary": "Company resolution is wrong.",
        "context": "Acme store sales",
        "hints": "look at gates/company_resolution.py",
        "allow_code_to_ai": True,
    }


def test_the_rca_request_matches_the_api_model() -> None:
    from rca_agent.models import RCARequest
    from rca_agent.ui.helpers import build_rca_request

    RCARequest(**build_rca_request(rca_state(), "AI-1"))


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"confirmed_culprit": None}, "Confirm the culprit"),
        ({"rca_consent_AI-1": False}, "Tick the box"),
        ({"rca_consent_AI-1": None}, "Tick the box"),
        ({"rca_hints_AI-1": "x" * 2001}, "2000"),
    ],
)
def test_build_rca_request_rejects_bad_input(overrides: dict, message: str) -> None:  # type: ignore[type-arg]
    from rca_agent.ui.helpers import build_rca_request

    with pytest.raises(ValueError, match=message):
        build_rca_request(rca_state(**overrides), "AI-1")


def test_consent_text_names_the_repos_and_every_provider_that_may_get_the_code() -> None:
    from rca_agent.ui.helpers import consent_text

    text = consent_text(["ai-supervisor", "ai-api"], ["openai", "nvidia"])
    assert "ai-supervisor" in text and "ai-api" in text
    assert "OpenAI" in text and "NVIDIA" in text and "if OpenAI fails" in text
    assert "masked" in text
    only = consent_text(["ai-supervisor"], ["openai"])
    assert "NVIDIA" not in only and "OpenAI" in only


# --- ticket lists and the progress strip ------------------------------------------------------

TICKETS = [
    {"key": "AI-102", "title": "Same company repeated", "status": "In Progress", "project": "AI"},
    {"key": "PAY-7", "title": "Refund fails", "status": "To Do", "project": "PAY"},
    {"key": "AI-9", "title": "Planner picks wrong tool", "status": "To Do", "project": "AI"},
]


def test_filter_tickets_matches_key_title_and_project_ignoring_case() -> None:
    from rca_agent.ui.helpers import filter_tickets

    assert filter_tickets(TICKETS, "") == TICKETS
    assert filter_tickets(TICKETS, "  ") == TICKETS
    assert [t["key"] for t in filter_tickets(TICKETS, "refund")] == ["PAY-7"]
    assert [t["key"] for t in filter_tickets(TICKETS, "ai-")] == ["AI-102", "AI-9"]
    assert [t["key"] for t in filter_tickets(TICKETS, "pay")] == ["PAY-7"]
    assert filter_tickets(TICKETS, "zzz") == []


def test_ticket_label_shows_key_then_title() -> None:
    from rca_agent.ui.helpers import ticket_label

    assert ticket_label(TICKETS[1]) == "PAY-7 - Refund fails"


@pytest.mark.parametrize(
    ("status", "colour"),
    [
        ("To Do", "gray"),
        ("To-Do", "gray"),
        ("In Progress", "blue"),
        ("IN PROGRESS", "blue"),
        ("In-Progress", "blue"),
        ("Done", "green"),
    ],
)
def test_status_badge_colours(status: str, colour: str) -> None:
    from rca_agent.ui.helpers import status_badge

    assert status_badge(status) == f":{colour}-badge[{status}]"
    assert status_badge("") == ":gray-badge[no status]"


def test_progress_starts_at_adding_evidence() -> None:
    from rca_agent.ui.helpers import progress_steps

    steps = progress_steps({}, "AI-1")
    assert steps == [
        ("Pick ticket", "done"),
        ("Add evidence", "current"),
        ("Confirm culprit", "todo"),
        ("Generate RCA", "todo"),
    ]


def test_progress_follows_the_session_state() -> None:
    from rca_agent.ui.helpers import progress_steps

    state = {"trace_key": "AI-1", "trace_analysis": {"digest": "x"}}
    assert [s for _, s in progress_steps(state, "AI-1")] == ["done", "done", "current", "todo"]
    state["confirmed_culprit"] = {"stage": "x"}
    assert [s for _, s in progress_steps(state, "AI-1")] == ["done", "done", "done", "current"]
    state["rca_report"] = {"summary": "x"}
    assert [s for _, s in progress_steps(state, "AI-1")] == ["done"] * 4
    # state that belongs to another ticket does not count
    assert [s for _, s in progress_steps(state, "AI-2")][1:] == ["current", "todo", "todo"]


def test_checklist_evidence_also_counts_as_evidence() -> None:
    from rca_agent.ui.helpers import progress_steps

    state = {"brief_key": "AI-1", "evidence_result": {"ready_for_rca": True}}
    assert progress_steps(state, "AI-1")[1] == ("Add evidence", "done")


def test_next_step_hint_names_the_current_step() -> None:
    from rca_agent.ui.helpers import next_step_hint, progress_steps

    assert "Analyze traces" in next_step_hint(progress_steps({}, "AI-1"))
    done = {
        "trace_key": "AI-1",
        "trace_analysis": {},
        "confirmed_culprit": {"x": 1},
        "rca_report": {"x": 1},
    }
    assert "copy" in next_step_hint(progress_steps(done, "AI-1")).lower()
