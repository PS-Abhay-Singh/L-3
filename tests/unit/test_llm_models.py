from __future__ import annotations

import pytest

from rca_agent.config import Settings
from rca_agent.llm.errors import AllProvidersFailed, AnalysisError, ModelRefusal, ProviderError
from rca_agent.llm.models import Attempt, LLMInfo


def test_nvidia_settings_defaults_and_blank_key_is_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NVIDIA_API_KEY", "")
    for name in ("NVIDIA_MODEL", "NVIDIA_BASE_URL"):
        monkeypatch.delenv(name, raising=False)
    s = Settings(_env_file=None)  # type: ignore[call-arg]
    assert s.nvidia_api_key is None
    assert s.nvidia_model == "meta/llama-3.3-70b-instruct"
    assert s.nvidia_base_url == "https://integrate.api.nvidia.com/v1"


def test_analysis_error_still_importable_from_ticket_analyzer() -> None:
    from rca_agent.agent.ticket_analyzer import AnalysisError as Reexported

    assert Reexported is AnalysisError


def test_refusal_and_all_failed_are_analysis_errors() -> None:
    assert issubclass(ModelRefusal, AnalysisError)
    assert issubclass(AllProvidersFailed, AnalysisError)
    assert not issubclass(ProviderError, AnalysisError)  # internal: triggers the fallback


def test_provider_error_carries_a_short_reason() -> None:
    assert ProviderError("rate limit").reason == "rate limit"


def test_llm_info_round_trips_json() -> None:
    info = LLMInfo(
        provider="nvidia",
        fallback_used=True,
        fallback_reason="openai failed (rate limit)",
        attempts=[
            Attempt(provider="openai", ok=False, error="rate limit"),
            Attempt(provider="nvidia", ok=True),
        ],
    )
    assert LLMInfo.model_validate_json(info.model_dump_json()) == info
