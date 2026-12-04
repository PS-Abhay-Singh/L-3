from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import openai
import pytest
from pydantic import BaseModel, ValidationError

from rca_agent.llm.errors import ModelRefusal, ProviderError
from rca_agent.llm.providers import NvidiaProvider, OpenAIProvider


class Answer(BaseModel):
    problem: str
    items: list[str]


GOOD_JSON = '{"problem": "p", "items": ["a", "b"]}'
MESSAGES = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Explain."},
]
REQ = httpx.Request("POST", "https://example.test/v1/chat/completions")


def http_error(cls: type[openai.APIStatusError], status: int) -> openai.APIStatusError:
    return cls("boom with SECRET details", response=httpx.Response(status, request=REQ), body=None)


class Script:
    """Fake `client.chat.completions`: each call pops the next scripted reply or raises it."""

    def __init__(self, *replies: Any) -> None:
        self.replies = list(replies)
        self.calls: list[dict[str, Any]] = []

    async def _next(self, kwargs: dict[str, Any]) -> Any:
        self.calls.append(kwargs)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply

    async def parse(self, **kwargs: Any) -> Any:
        return await self._next(kwargs)

    async def create(self, **kwargs: Any) -> Any:
        return await self._next(kwargs)


def client_with(script: Script) -> Any:
    return SimpleNamespace(chat=SimpleNamespace(completions=script))


def parsed_reply(parsed: Any, refusal: str | None = None) -> Any:
    msg = SimpleNamespace(refusal=refusal, parsed=parsed)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


def text_reply(content: str | None) -> Any:
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=content))])


# --- OpenAI ------------------------------------------------------------------------------


async def test_openai_provider_uses_structured_output() -> None:
    script = Script(parsed_reply(Answer(problem="p", items=[])))
    provider = OpenAIProvider(model="gpt-x", client=client_with(script))
    result = await provider.parse(MESSAGES, Answer)
    assert result == Answer(problem="p", items=[])
    call = script.calls[0]
    assert call["response_format"] is Answer
    assert call["model"] == "gpt-x"
    assert call["messages"] == MESSAGES
    assert call["temperature"] == 0.2
    assert provider.name == "openai"


async def test_openai_refusal_raises_model_refusal() -> None:
    script = Script(parsed_reply(None, refusal="no"))
    with pytest.raises(ModelRefusal):
        await OpenAIProvider(model="m", client=client_with(script)).parse(MESSAGES, Answer)


async def test_openai_parsed_none_is_provider_error() -> None:
    script = Script(parsed_reply(None))
    with pytest.raises(ProviderError) as info:
        await OpenAIProvider(model="m", client=client_with(script)).parse(MESSAGES, Answer)
    assert info.value.reason == "no usable output"


SDK_ERRORS = [
    (openai.APITimeoutError(request=REQ), "timeout"),
    (openai.APIConnectionError(request=REQ), "connection error"),
    (http_error(openai.RateLimitError, 429), "rate limit"),
    (http_error(openai.AuthenticationError, 401), "auth error"),
    (http_error(openai.PermissionDeniedError, 403), "auth error"),
    (http_error(openai.InternalServerError, 500), "server error"),
    (http_error(openai.BadRequestError, 400), "bad request"),
]


@pytest.mark.parametrize(("exc", "reason"), SDK_ERRORS)
async def test_openai_sdk_errors_map_to_short_reasons(exc: Exception, reason: str) -> None:
    script = Script(exc)
    with pytest.raises(ProviderError) as info:
        await OpenAIProvider(model="m", client=client_with(script)).parse(MESSAGES, Answer)
    assert info.value.reason == reason
    assert "SECRET" not in str(info.value)  # raw exception text never leaks


# --- NVIDIA ------------------------------------------------------------------------------


def nvidia(script: Script) -> NvidiaProvider:
    return NvidiaProvider(model="nv-model", client=client_with(script))


async def test_nvidia_adds_schema_to_system_message() -> None:
    script = Script(text_reply(GOOD_JSON))
    await nvidia(script).parse(MESSAGES, Answer)
    sent = script.calls[0]["messages"]
    assert sent[0]["role"] == "system" and sent[0]["content"].startswith("You are helpful.")
    assert '"problem"' in sent[0]["content"] and "ONLY" in sent[0]["content"]
    assert sent[1] == MESSAGES[1]
    assert script.calls[0]["model"] == "nv-model"
    assert MESSAGES[0]["content"] == "You are helpful."  # input list not mutated


async def test_nvidia_parses_bare_json() -> None:
    assert await nvidia(Script(text_reply(GOOD_JSON))).parse(MESSAGES, Answer) == Answer(
        problem="p", items=["a", "b"]
    )


async def test_nvidia_parses_fenced_json() -> None:
    reply = text_reply(f"```json\n{GOOD_JSON}\n```")
    assert (await nvidia(Script(reply)).parse(MESSAGES, Answer)).problem == "p"


async def test_nvidia_parses_json_inside_prose() -> None:
    reply = text_reply(f"Sure! Here you go: {GOOD_JSON} Hope that helps.")
    assert (await nvidia(Script(reply)).parse(MESSAGES, Answer)).items == ["a", "b"]


async def test_nvidia_repairs_once_then_succeeds() -> None:
    script = Script(text_reply('{"problem": "p"'), text_reply(GOOD_JSON))
    result = await nvidia(script).parse(MESSAGES, Answer)
    assert result.problem == "p" and len(script.calls) == 2
    repair = script.calls[1]["messages"]
    assert repair[-2]["role"] == "assistant" and repair[-1]["role"] == "user"


async def test_nvidia_invalid_twice_raises_invalid_json() -> None:
    script = Script(text_reply("not json"), text_reply('{"problem": 5}'))
    with pytest.raises(ProviderError) as info:
        await nvidia(script).parse(MESSAGES, Answer)
    assert info.value.reason == "invalid JSON" and len(script.calls) == 2


async def test_nvidia_empty_reply_is_no_usable_output() -> None:
    for empty in (None, "", "   "):
        with pytest.raises(ProviderError) as info:
            await nvidia(Script(text_reply(empty))).parse(MESSAGES, Answer)
        assert info.value.reason == "no usable output"


async def test_nvidia_sdk_error_maps_reason() -> None:
    script = Script(http_error(openai.RateLimitError, 429))
    with pytest.raises(ProviderError) as info:
        await nvidia(script).parse(MESSAGES, Answer)
    assert info.value.reason == "rate limit"


def test_nvidia_client_points_at_nvidia_base_url() -> None:
    provider = NvidiaProvider(model="m", api_key="not-a-real-key")  # noqa: S106
    assert str(provider._client.base_url).startswith("https://integrate.api.nvidia.com")
    assert provider.name == "nvidia"


# --- Review fixes: failures the SDK raises outside openai.APIError -----------------------


def _completion_error(cls: type[Exception]) -> Exception:
    if cls is openai.LengthFinishReasonError:
        return cls(completion=SimpleNamespace(usage=None, choices=[]))  # type: ignore[call-arg]
    return cls()


ODD_FAILURES = [
    (_completion_error(openai.LengthFinishReasonError), "output too long"),
    (_completion_error(openai.ContentFilterFinishReasonError), "content filter"),
    (IndexError("empty choices"), "no usable output"),
]


@pytest.mark.parametrize(("exc", "reason"), ODD_FAILURES)
async def test_openai_unusual_failures_become_provider_errors(exc: Exception, reason: str) -> None:
    with pytest.raises(ProviderError) as info:
        await OpenAIProvider(model="m", client=client_with(Script(exc))).parse(MESSAGES, Answer)
    assert info.value.reason == reason


async def test_openai_invalid_parsed_output_is_provider_error_without_content() -> None:
    try:
        Answer.model_validate({"problem": "SECRET-TEXT", "items": "not a list"})
    except ValidationError as bad:
        script = Script(bad)
    with pytest.raises(ProviderError) as info:
        await OpenAIProvider(model="m", client=client_with(script)).parse(MESSAGES, Answer)
    assert info.value.reason == "no usable output"
    assert info.value.__cause__ is None  # the model's text must not travel in the traceback


async def test_nvidia_empty_choices_is_provider_error() -> None:
    empty = SimpleNamespace(choices=[])
    with pytest.raises(ProviderError) as info:
        await nvidia(Script(empty)).parse(MESSAGES, Answer)
    assert info.value.reason == "no usable output"


def test_clients_fail_fast_so_the_fallback_fits_in_the_ui_timeout() -> None:
    from rca_agent.llm.providers import REQUEST_TIMEOUT_SECONDS

    for provider in (
        OpenAIProvider(model="m", api_key="not-a-real-key"),  # noqa: S106
        NvidiaProvider(model="m", api_key="not-a-real-key"),  # noqa: S106
    ):
        assert provider._client.max_retries == 0
        assert provider._client.timeout == REQUEST_TIMEOUT_SECONDS
    # worst case: OpenAI once + NVIDIA twice (repair), all inside the UI's wait
    from rca_agent.ui.helpers import UI_TIMEOUT_SECONDS

    assert 3 * REQUEST_TIMEOUT_SECONDS < UI_TIMEOUT_SECONDS
