from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest
from pydantic import SecretStr

from rca_agent.config import Settings
from rca_agent.llm import ProviderChain, build_chain
from rca_agent.llm.errors import AllProvidersFailed, AnalysisError, ProviderError
from rca_agent.llm.providers import NvidiaProvider, OpenAIProvider

REQ = httpx.Request("POST", "https://example.test/v1/chat/completions")
B64 = "aGVsbG8="


class Script:
    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def client_with(script: Script) -> Any:
    return SimpleNamespace(chat=SimpleNamespace(completions=script))


def text_reply(content: str | None) -> Any:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


async def test_openai_read_image_sends_data_url_and_returns_text() -> None:
    script = Script(text_reply("Error 500 on /reports"))
    provider = OpenAIProvider(model="gpt-x", client=client_with(script))
    assert provider.supports_vision is True
    assert await provider.read_image(B64, "image/png") == "Error 500 on /reports"
    call = script.calls[0]
    assert call["model"] == "gpt-x"
    parts = call["messages"][-1]["content"]
    assert {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{B64}"}} in parts


async def test_read_image_empty_reply_and_sdk_error_become_provider_errors() -> None:
    provider = OpenAIProvider(model="m", client=client_with(Script(text_reply("  "))))
    with pytest.raises(ProviderError) as info:
        await provider.read_image(B64, "image/png")
    assert info.value.reason == "no usable output"

    rate = openai.RateLimitError("SECRET", response=httpx.Response(429, request=REQ), body=None)
    provider = OpenAIProvider(model="m", client=client_with(Script(rate)))
    with pytest.raises(ProviderError) as info:
        await provider.read_image(B64, "image/jpeg")
    assert info.value.reason == "rate limit"


async def test_nvidia_reads_images_only_with_a_vision_model() -> None:
    assert NvidiaProvider(model="text", api_key="k").supports_vision is False  # noqa: S106
    script = Script(text_reply("seen"))
    provider = NvidiaProvider(model="text", vision_model="vis", client=client_with(script))
    assert provider.supports_vision is True
    assert await provider.read_image(B64, "image/jpeg") == "seen"
    assert script.calls[0]["model"] == "vis"
    with pytest.raises(ProviderError):
        await NvidiaProvider(model="text", api_key="k").read_image(B64, "image/png")  # noqa: S106


class FakeProvider:
    def __init__(self, name: str, *, vision: bool, result: Any = "text") -> None:
        self.name = name
        self.supports_vision = vision
        self._result = result
        self.read_calls = 0

    async def parse(self, messages: Any, schema: Any) -> Any:  # pragma: no cover
        raise AssertionError("not used")

    async def read_image(self, image_b64: str, mime: str) -> str:
        self.read_calls += 1
        if isinstance(self._result, Exception):
            raise self._result
        return str(self._result)


async def test_transcribe_skips_providers_that_cannot_read_images() -> None:
    text_only = FakeProvider("openai", vision=False)
    reader = FakeProvider("nvidia", vision=True, result="from nvidia")
    result = await ProviderChain([text_only, reader]).transcribe_image(B64, "image/png")
    assert result.parsed == "from nvidia"
    assert text_only.read_calls == 0
    # the skipped provider is not a failure, so this is not shown as a fallback
    assert result.info.provider == "nvidia" and result.info.fallback_used is False


async def test_transcribe_falls_back_to_second_vision_provider() -> None:
    chain = ProviderChain(
        [
            FakeProvider("openai", vision=True, result=ProviderError("timeout")),
            FakeProvider("nvidia", vision=True, result="ok"),
        ]
    )
    result = await chain.transcribe_image(B64, "image/png")
    assert result.info.fallback_used is True
    assert result.info.fallback_reason == "openai failed (timeout)"


async def test_transcribe_with_no_vision_provider_explains_how_to_fix_it() -> None:
    chain = ProviderChain([FakeProvider("nvidia", vision=False)])
    with pytest.raises(AnalysisError, match="NVIDIA_VISION_MODEL"):
        await chain.transcribe_image(B64, "image/png")


async def test_transcribe_all_failed_lists_reasons() -> None:
    chain = ProviderChain(
        [
            FakeProvider("openai", vision=True, result=ProviderError("rate limit")),
            FakeProvider("nvidia", vision=True, result=ProviderError("timeout")),
        ]
    )
    with pytest.raises(AllProvidersFailed, match="openai: rate limit; nvidia: timeout"):
        await chain.transcribe_image(B64, "image/png")


def test_build_chain_vision_names_follow_settings() -> None:
    base: dict[str, Any] = {"_env_file": None, "nvidia_api_key": SecretStr("nv")}
    no_vision = Settings(**base, openai_api_key=SecretStr("sk"))
    assert build_chain(no_vision).vision_names == ["openai"]
    with_vision = Settings(**base, nvidia_vision_model="meta/vision")
    assert build_chain(with_vision).vision_names == ["nvidia"]
    assert build_chain(Settings(_env_file=None)).vision_names == []
