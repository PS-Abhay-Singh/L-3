"""LLM access with an ordered provider chain (OpenAI first, NVIDIA as fallback).

See `chain.build_chain` for the order and `chain.ProviderChain.parse` for the fallback itself.
"""

from rca_agent.llm.chain import ProviderChain, build_chain, configured_provider_names
from rca_agent.llm.errors import AllProvidersFailed, AnalysisError, ModelRefusal, ProviderError
from rca_agent.llm.models import Attempt, LLMInfo, LLMResult

__all__ = [
    "AllProvidersFailed",
    "AnalysisError",
    "Attempt",
    "LLMInfo",
    "LLMResult",
    "ModelRefusal",
    "ProviderChain",
    "ProviderError",
    "build_chain",
    "configured_provider_names",
]
