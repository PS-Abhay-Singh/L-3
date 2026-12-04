from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from rca_agent.agent.trace_analysis import TraceAnalyzer
from rca_agent.config import Settings
from rca_agent.llm import AnalysisError, ProviderChain, ProviderError
from rca_agent.models import (
    ChatTurn,
    LLMChatReply,
    LLMTraceAnalysis,
    Suspect,
    Ticket,
    TraceAnalysisRequest,
    TraceChatRequest,
    TraceFile,
)

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "langfuse_pipeline.json"
RAW = FIXTURE.read_text(encoding="utf-8")
TICKET = Ticket(key="AI-1", title="Wrong company picked", description="Answer used the wrong id")
REAL_ID = "aaaaaaaaaaaaaaa6"  # retrieve_chunks in the fixture


def suspect(
    ids: list[str], *, confidence: str = "medium", evidence: list[str] | None = None
) -> Suspect:
    return Suspect(
        stage="company resolution",
        observation_ids=ids,
        evidence=evidence or [],
        why="all candidates share one id",
        confidence=confidence,  # type: ignore[arg-type]
        check_next=["Open gate.company_resolution in Langfuse"],
    )


class FakeProvider:
    def __init__(self, name: str, result: Any) -> None:
        self.name = name
        self.supports_vision = False
        self._result = result
        self.prompts: list[str] = []

    async def parse(self, messages: Any, schema: Any) -> Any:
        self.prompts.append(messages[-1]["content"])
        if isinstance(self._result, Exception):
            raise self._result
        return self._result

    async def read_image(self, image_b64: str, mime: str) -> str:  # pragma: no cover
        raise AssertionError


def analysis(suspects: list[Suspect], ready: bool = True) -> LLMTraceAnalysis:
    return LLMTraceAnalysis(
        summary="Company resolution looks wrong.",
        suspects=suspects,
        ready_for_phase3=ready,
        missing_info=[],
    )


def analyzer(settings: Settings, provider: Any) -> TraceAnalyzer:
    return TraceAnalyzer(settings, chain=ProviderChain([provider]))


def request(*contents: str, context: str = "") -> TraceAnalysisRequest:
    files = [TraceFile(name=f"t{i}.json", content=c) for i, c in enumerate(contents)]
    return TraceAnalysisRequest(traces=files, context=context)


# --- analysis -----------------------------------------------------------------------------


async def test_analysis_sends_a_masked_digest_and_returns_validated_suspects(
    dev_settings: Settings,
) -> None:
    provider = FakeProvider(
        "openai", analysis([suspect([REAL_ID, "ffffffffffffffff"], evidence=["ids repeat"])])
    )
    result = await analyzer(dev_settings, provider).analyze(
        TICKET, request(RAW, context="please check password=hunter2-SECRET and stage 12302")
    )
    prompt = provider.prompts[0]
    assert "retrieve_chunks" in prompt and "stage 12302" in prompt and "AI-1" in prompt
    assert "hunter2-SECRET" not in prompt and result.redactions >= 1
    assert "pk-lf" not in prompt
    # the invented id is removed and the user is told
    assert result.suspects[0].observation_ids == [REAL_ID]
    assert any("not in the traces" in w for w in result.warnings)
    assert result.ready_for_phase3 is True
    assert "[aaaaaaaaaaaaaaa6] retrieve_chunks" in result.digest
    assert result.llm is not None and result.llm.provider == "openai"
    [summary] = result.traces
    assert summary.session_id == "stage-session-12302" and summary.steps == 9


async def test_a_suspect_with_no_backing_is_capped_at_low_and_blocks_phase3(
    dev_settings: Settings,
) -> None:
    provider = FakeProvider("openai", analysis([suspect(["ffffffffffffffff"])], ready=True))
    result = await analyzer(dev_settings, provider).analyze(TICKET, request(RAW))
    assert result.suspects[0].confidence == "low"
    assert result.ready_for_phase3 is False  # the AI may only be stricter than the rules


async def test_ready_needs_a_medium_or_high_suspect(dev_settings: Settings) -> None:
    low = FakeProvider("openai", analysis([suspect([REAL_ID], confidence="low")], ready=True))
    result = await analyzer(dev_settings, low).analyze(TICKET, request(RAW))
    assert result.ready_for_phase3 is False
    none = FakeProvider("openai", analysis([], ready=True))
    assert (
        await analyzer(dev_settings, none).analyze(TICKET, request(RAW))
    ).ready_for_phase3 is False


async def test_files_that_are_not_traces_are_skipped_with_a_warning(
    dev_settings: Settings,
) -> None:
    provider = FakeProvider("openai", analysis([suspect([REAL_ID])]))
    result = await analyzer(dev_settings, provider).analyze(
        TICKET, request("this is not json", RAW)
    )
    assert any("t0.json" in w and "not a Langfuse trace" in w for w in result.warnings)
    assert len(result.traces) == 1 and len(provider.prompts) == 1


async def test_no_readable_trace_means_no_ai_call(dev_settings: Settings) -> None:
    provider = FakeProvider("openai", analysis([]))
    result = await analyzer(dev_settings, provider).analyze(TICKET, request('{"a": 1}'))
    assert provider.prompts == [] and result.suspects == [] and result.ready_for_phase3 is False
    assert result.llm is None and "No Langfuse trace" in result.summary


async def test_two_sessions_are_both_in_the_digest(dev_settings: Settings) -> None:
    other = json.loads(RAW)
    other["trace"]["sessionId"] = "stage-session-12298"
    other["trace"]["id"] = "second-trace"
    provider = FakeProvider("openai", analysis([suspect([REAL_ID])]))
    result = await analyzer(dev_settings, provider).analyze(TICKET, request(RAW, json.dumps(other)))
    assert "stage-session-12302" in provider.prompts[0]
    assert "stage-session-12298" in provider.prompts[0]
    assert len(result.traces) == 2


async def test_a_huge_trace_is_cut_to_the_budget(dev_settings: Settings) -> None:
    raw = json.loads(RAW)
    raw["observations"] = [
        {
            "id": f"bbbbbbbbbbbb{i:04d}",
            "name": f"step_{i}",
            "type": "CHAIN",
            "latency": 0.5,
            "startTime": "2026-11-19T21:38:20.060Z",
        }
        for i in range(2000)
    ]
    small = dev_settings.model_copy(update={"max_trace_chars": 6000})
    provider = FakeProvider("openai", analysis([]))
    await analyzer(small, provider).analyze(TICKET, request(json.dumps(raw)))
    assert len(provider.prompts[0]) < 6000 + 4000  # budget plus the fixed ticket/context part


async def test_no_provider_is_an_analysis_error(dev_settings: Settings) -> None:
    with pytest.raises(AnalysisError, match="OPENAI_API_KEY"):
        await TraceAnalyzer(dev_settings).analyze(TICKET, request(RAW))


async def test_fallback_is_reported(dev_settings: Settings) -> None:
    chain = ProviderChain(
        [
            FakeProvider("openai", ProviderError("rate limit")),
            FakeProvider("nvidia", analysis([suspect([REAL_ID])])),
        ]
    )
    result = await TraceAnalyzer(dev_settings, chain=chain).analyze(TICKET, request(RAW))
    assert result.llm is not None and result.llm.fallback_used is True


def test_request_limits() -> None:
    with pytest.raises(ValidationError):
        TraceAnalysisRequest(traces=[])
    with pytest.raises(ValidationError):
        TraceAnalysisRequest(traces=[TraceFile(name="a", content="x")] * 6)
    with pytest.raises(ValidationError):
        TraceAnalysisRequest(traces=[TraceFile(name="a", content="x")], context="x" * 5001)


# --- chat ---------------------------------------------------------------------------------


async def digest_for(settings: Settings) -> Any:
    provider = FakeProvider("openai", analysis([suspect([REAL_ID], evidence=["x"])]))
    return await analyzer(settings, provider).analyze(TICKET, request(RAW))


def chat_request(done: Any, message: str, history: list[ChatTurn] | None = None) -> Any:
    return TraceChatRequest(
        digest=done.digest,
        summary=done.summary,
        suspects=done.suspects,
        context="stage 12302",
        history=history or [],
        message=message,
    )


async def test_chat_answers_from_the_digest_and_can_revise_the_suspect(
    dev_settings: Settings,
) -> None:
    done = await digest_for(dev_settings)
    revised = suspect([REAL_ID, "ffffffffffffffff"], confidence="high", evidence=["e"])
    reply = LLMChatReply(
        reply="Agreed: the ids repeat.", suspects=[revised], ready_for_phase3=True, questions=[]
    )
    provider = FakeProvider("openai", reply)
    history = [ChatTurn(role="user", content="earlier q"), ChatTurn(role="assistant", content="a")]
    out = await analyzer(dev_settings, provider).chat(
        TICKET, chat_request(done, "Is it the planner? my password=hunter2-SECRET", history)
    )
    prompt = provider.prompts[0]
    assert "retrieve_chunks" in prompt and "earlier q" in prompt and "Is it the planner" in prompt
    assert "hunter2-SECRET" not in prompt and out.redactions >= 1
    assert out.reply == "Agreed: the ids repeat."
    assert out.suspects[0].observation_ids == [REAL_ID]  # invented id removed
    assert out.ready_for_phase3 is True
    assert any("not in the traces" in w for w in out.warnings)
    assert out.llm is not None and out.llm.provider == "openai"


async def test_chat_cannot_declare_ready_without_a_backed_medium_suspect(
    dev_settings: Settings,
) -> None:
    done = await digest_for(dev_settings)
    reply = LLMChatReply(
        reply="Sure.", suspects=[suspect(["ffffffffffffffff"])], ready_for_phase3=True, questions=[]
    )
    out = await analyzer(dev_settings, FakeProvider("openai", reply)).chat(
        TICKET, chat_request(done, "ok?")
    )
    assert out.ready_for_phase3 is False and out.suspects[0].confidence == "low"


async def test_chat_failure_is_an_analysis_error(dev_settings: Settings) -> None:
    done = await digest_for(dev_settings)
    provider = FakeProvider("openai", ProviderError("timeout"))
    with pytest.raises(AnalysisError, match="openai: timeout"):
        await analyzer(dev_settings, provider).chat(TICKET, chat_request(done, "hi"))


def test_chat_request_limits() -> None:
    base: dict[str, Any] = {"digest": "d", "summary": "", "suspects": [], "context": ""}
    with pytest.raises(ValidationError):
        TraceChatRequest(**base, history=[], message="")
    with pytest.raises(ValidationError):
        TraceChatRequest(**base, history=[], message="x" * 2001)
    turns = [ChatTurn(role="user", content="a")] * 21
    with pytest.raises(ValidationError):
        TraceChatRequest(**base, history=turns, message="hi")
