"""Phase 1: turn a Ticket into a TicketBrief using the LLM provider chain.

The chain tries OpenAI first and NVIDIA as a fallback (see `rca_agent.llm`). In dev mode with no
provider configured, a canned brief next to the sample ticket is used instead.
"""

from __future__ import annotations

import json

from openai import AsyncOpenAI

from rca_agent.agent.prompts import TICKET_BRIEF_SYSTEM, format_ticket_for_prompt
from rca_agent.config import Settings
from rca_agent.llm import LLMInfo, ProviderChain, build_chain
from rca_agent.llm.chain import NO_PROVIDER_MESSAGE
from rca_agent.llm.errors import AnalysisError as AnalysisError  # re-exported for callers
from rca_agent.models import Ticket, TicketBrief

CANNED_INFO = LLMInfo(provider="canned", fallback_used=False, fallback_reason=None, attempts=[])


class TicketAnalyzer:
    def __init__(
        self,
        settings: Settings,
        client: AsyncOpenAI | None = None,
        chain: ProviderChain | None = None,
    ) -> None:
        self._settings = settings
        # `client` (an OpenAI client, mainly for tests) becomes a single-provider chain.
        self._chain = chain if chain is not None else build_chain(settings, openai_client=client)

    async def brief(self, ticket: Ticket) -> TicketBrief:
        brief, _ = await self.brief_with_info(ticket)
        return brief

    async def brief_with_info(self, ticket: Ticket) -> tuple[TicketBrief, LLMInfo]:
        """The brief plus which provider answered (and whether a fallback happened)."""
        if not self._chain.configured:
            return self._canned_brief(ticket), CANNED_INFO

        # The fallback (OpenAI -> NVIDIA) happens inside the chain; see rca_agent.llm.chain.
        result = await self._chain.parse(
            [
                {"role": "system", "content": TICKET_BRIEF_SYSTEM},
                {"role": "user", "content": format_ticket_for_prompt(ticket, self._settings)},
            ],
            TicketBrief,
        )
        return result.parsed, result.info

    def _canned_brief(self, ticket: Ticket) -> TicketBrief:
        """Dev mode with no provider: use <KEY>.brief.json next to the sample ticket."""
        path = self._settings.sample_tickets_dir / f"{ticket.key}.brief.json"
        if self._settings.dev_mode and path.exists():
            return TicketBrief.model_validate(json.loads(path.read_text(encoding="utf-8")))
        raise AnalysisError(f"{NO_PROVIDER_MESSAGE} (There is no canned brief for this ticket.)")
