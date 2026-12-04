"""The fallback, in one place.

`build_chain` decides the order of providers. `ProviderChain.parse` tries them in that order: if
one fails it records why, logs it, and moves to the next. The caller gets the answer plus an
`LLMInfo` saying who answered and whether a fallback happened.
"""

from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import TypeVar

from openai import AsyncOpenAI
from pydantic import BaseModel

from rca_agent.config import Settings
from rca_agent.llm.errors import AllProvidersFailed, AnalysisError, ProviderError
from rca_agent.llm.models import Attempt, LLMInfo, LLMResult
from rca_agent.llm.providers import Messages, NvidiaProvider, OpenAIProvider, Provider

log = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)
R = TypeVar("R")

NO_PROVIDER_MESSAGE = "No LLM provider is configured. Set OPENAI_API_KEY or NVIDIA_API_KEY in .env."
NO_VISION_MESSAGE = (
    "No configured AI provider can read images. Set OPENAI_API_KEY, or set NVIDIA_VISION_MODEL "
    "(a vision-capable model) together with NVIDIA_API_KEY."
)


class ProviderChain:
    def __init__(self, providers: Sequence[Provider]) -> None:
        self._providers = list(providers)

    @property
    def names(self) -> list[str]:
        return [p.name for p in self._providers]

    @property
    def configured(self) -> bool:
        return bool(self._providers)

    @property
    def vision_names(self) -> list[str]:
        """The providers that can read images, in the order they are tried."""
        return [p.name for p in self._providers if p.supports_vision]

    async def parse(self, messages: Messages, schema: type[T]) -> LLMResult[T]:
        if not self._providers:
            raise AnalysisError(NO_PROVIDER_MESSAGE)
        return await self._run(self._providers, lambda p: p.parse(messages, schema))

    async def transcribe_image(self, image_b64: str, mime: str) -> LLMResult[str]:
        """Read an image into text. Same fallback as `parse`, over vision-capable providers."""
        readers = [p for p in self._providers if p.supports_vision]
        if not readers:
            raise AnalysisError(NO_VISION_MESSAGE)
        return await self._run(readers, lambda p: p.read_image(image_b64, mime))

    async def _run(
        self, providers: list[Provider], call: Callable[[Provider], Awaitable[R]]
    ) -> LLMResult[R]:
        """THE FALLBACK LOOP: try each provider in order until one answers."""
        attempts: list[Attempt] = []
        for index, provider in enumerate(providers):
            try:
                answer = await call(provider)
            except ProviderError as exc:
                attempts.append(Attempt(provider=provider.name, ok=False, error=exc.reason))
                following = providers[index + 1 :]
                log.warning(
                    "%s failed (%s); %s",
                    provider.name,
                    exc.reason,
                    f"switching to {following[0].name}" if following else "no more providers",
                )
                continue
            # A ModelRefusal is not caught above on purpose: a refusal is an answer, so it
            # propagates and the next provider is NOT asked.
            attempts.append(Attempt(provider=provider.name, ok=True))
            log.info("answered by %s", provider.name)
            return LLMResult(parsed=answer, info=_info(provider.name, attempts))

        detail = "; ".join(f"{a.provider}: {a.error}" for a in attempts)
        raise AllProvidersFailed(f"All LLM providers failed: {detail}")


def _info(answered_by: str, attempts: list[Attempt]) -> LLMInfo:
    failed = [a for a in attempts if not a.ok]
    return LLMInfo(
        provider=answered_by,
        fallback_used=bool(failed),
        fallback_reason=f"{failed[0].provider} failed ({failed[0].error})" if failed else None,
        attempts=attempts,
    )


def configured_provider_names(settings: Settings) -> list[str]:
    """Provider names in the order they are tried, without building any client."""
    names = []
    if settings.openai_api_key:
        names.append("openai")
    if settings.nvidia_api_key:
        names.append("nvidia")
    return names


def build_chain(settings: Settings, *, openai_client: AsyncOpenAI | None = None) -> ProviderChain:
    """THE ORDER IS DEFINED HERE: OpenAI first, NVIDIA second (the fallback).

    A provider is only included if its key is set (an injected `openai_client` counts for OpenAI).
    With one key set, that provider answers alone.
    """
    providers: list[Provider] = []
    if openai_client is not None or settings.openai_api_key:
        providers.append(
            OpenAIProvider(
                model=settings.openai_model,
                api_key=settings.openai_api_key.get_secret_value()
                if settings.openai_api_key
                else None,
                client=openai_client,
            )
        )
    if settings.nvidia_api_key:
        providers.append(
            NvidiaProvider(
                model=settings.nvidia_model,
                api_key=settings.nvidia_api_key.get_secret_value(),
                base_url=settings.nvidia_base_url,
                vision_model=settings.nvidia_vision_model,
            )
        )
    return ProviderChain(providers)
