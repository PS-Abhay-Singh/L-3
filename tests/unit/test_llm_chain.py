from __future__ import annotations

import logging
from typing import Any

import pytest
from pydantic import BaseModel

from rca_agent.config import Settings
from rca_agent.llm import ProviderChain, build_chain, configured_provider_names
from rca_agent.llm.errors import AllProvidersFailed, AnalysisError, ModelRefusal, ProviderError


class Answer(BaseModel):
    text: str


MESSAGES = [
    {"role": "system", "content": "sys"},
    {"role": "user", "content": "TOPSECRET-12345 please explain"},
]


class FakeProvider:
    def __init__(self, name: str, result: Answer | Exception) -> None:
        self.name = name
        self._result = result
        self.calls = 0

    async def parse(self, messages: Any, schema: Any) -> Answer:
        self.calls += 1
        if isinstance(self._result, Exception):
            raise self._result
        return self._result


def settings(**kw: Any) -> Settings:
    return Settings(_env_file=None, **kw)  # type: ignore[call-arg]


async def test_primary_success_does_not_call_fallback() -> None:
    openai_p, nvidia_p = (
        FakeProvider("openai", Answer(text="a")),
        FakeProvider("nvidia", Answer(text="b")),
    )
    result = await ProviderChain([openai_p, nvidia_p]).parse(MESSAGES, Answer)
    assert result.parsed.text == "a"
    assert result.info.provider == "openai"
    assert result.info.fallback_used is False and result.info.fallback_reason is None
    assert nvidia_p.calls == 0
    assert [(a.provider, a.ok) for a in result.info.attempts] == [("openai", True)]


async def test_primary_failure_uses_fallback_and_says_so() -> None:
    chain = ProviderChain(
        [
            FakeProvider("openai", ProviderError("rate limit")),
            FakeProvider("nvidia", Answer(text="b")),
        ]
    )
    result = await chain.parse(MESSAGES, Answer)
    assert result.parsed.text == "b"
    assert result.info.provider == "nvidia"
    assert result.info.fallback_used is True
    assert result.info.fallback_reason == "openai failed (rate limit)"
    assert [(a.provider, a.ok, a.error) for a in result.info.attempts] == [
        ("openai", False, "rate limit"),
        ("nvidia", True, None),
    ]


async def test_refusal_does_not_fall_back() -> None:
    fallback = FakeProvider("nvidia", Answer(text="b"))
    chain = ProviderChain([FakeProvider("openai", ModelRefusal("no")), fallback])
    with pytest.raises(ModelRefusal):
        await chain.parse(MESSAGES, Answer)
    assert fallback.calls == 0


async def test_all_failed_lists_each_attempt_by_reason() -> None:
    chain = ProviderChain(
        [
            FakeProvider("openai", ProviderError("rate limit")),
            FakeProvider("nvidia", ProviderError("timeout")),
        ]
    )
    with pytest.raises(AllProvidersFailed) as info:
        await chain.parse(MESSAGES, Answer)
    assert str(info.value) == "All LLM providers failed: openai: rate limit; nvidia: timeout"


async def test_failures_are_logged_without_content(caplog: pytest.LogCaptureFixture) -> None:
    chain = ProviderChain(
        [
            FakeProvider("openai", ProviderError("rate limit")),
            FakeProvider("nvidia", Answer(text="b")),
        ]
    )
    with caplog.at_level(logging.INFO, logger="rca_agent.llm.chain"):
        await chain.parse(MESSAGES, Answer)
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "openai" in warnings[0].getMessage() and "nvidia" in warnings[0].getMessage()
    assert "rate limit" in warnings[0].getMessage()
    assert any("answered by nvidia" in r.getMessage() for r in caplog.records)
    assert "TOPSECRET-12345" not in caplog.text


async def test_single_provider_chain_works_alone() -> None:
    result = await ProviderChain([FakeProvider("nvidia", Answer(text="b"))]).parse(MESSAGES, Answer)
    assert result.info.provider == "nvidia" and result.info.fallback_used is False


async def test_single_failing_provider_raises_all_failed() -> None:
    with pytest.raises(AllProvidersFailed, match="nvidia: timeout"):
        await ProviderChain([FakeProvider("nvidia", ProviderError("timeout"))]).parse(
            MESSAGES, Answer
        )


async def test_empty_chain_raises_analysis_error_naming_both_keys() -> None:
    chain = ProviderChain([])
    assert chain.configured is False and chain.names == []
    with pytest.raises(AnalysisError, match="OPENAI_API_KEY.*NVIDIA_API_KEY"):
        await chain.parse(MESSAGES, Answer)


def test_build_chain_order_and_names() -> None:
    both = settings(openai_api_key="sk-test", nvidia_api_key="nv-test")  # noqa: S106
    assert build_chain(both).names == ["openai", "nvidia"]  # OpenAI first, NVIDIA is the fallback
    assert configured_provider_names(both) == ["openai", "nvidia"]

    only_nvidia = settings(nvidia_api_key="nv-test")  # noqa: S106
    assert build_chain(only_nvidia).names == ["nvidia"]
    assert configured_provider_names(only_nvidia) == ["nvidia"]

    assert build_chain(settings()).names == []
    assert configured_provider_names(settings()) == []


def test_build_chain_with_injected_openai_client_needs_no_key() -> None:
    fake_client: Any = object()
    assert build_chain(settings(), openai_client=fake_client).names == ["openai"]
