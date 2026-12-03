"""Phase 1: turn a Ticket into a TicketBrief using OpenAI Structured Outputs."""

from __future__ import annotations

import json

from openai import AsyncOpenAI

from rca_agent.agent.prompts import TICKET_BRIEF_SYSTEM, format_ticket_for_prompt
from rca_agent.config import Settings
from rca_agent.models import Ticket, TicketBrief


class AnalysisError(Exception):
    pass


class TicketAnalyzer:
    def __init__(self, settings: Settings, client: AsyncOpenAI | None = None) -> None:
        self._settings = settings
        if client is None and settings.openai_api_key:
            client = AsyncOpenAI(api_key=settings.openai_api_key.get_secret_value())
        self._client = client

    async def brief(self, ticket: Ticket) -> TicketBrief:
        if self._client is None:
            return self._canned_brief(ticket)

        completion = await self._client.chat.completions.parse(
            model=self._settings.openai_model,
            messages=[
                {"role": "system", "content": TICKET_BRIEF_SYSTEM},
                {
                    "role": "user",
                    "content": format_ticket_for_prompt(ticket, self._settings),
                },
            ],
            response_format=TicketBrief,
            temperature=0.2,
        )
        message = completion.choices[0].message
        if message.refusal:
            raise AnalysisError(f"Model refused: {message.refusal}")
        if message.parsed is None:
            raise AnalysisError("Model returned no structured output")
        return message.parsed

    def _canned_brief(self, ticket: Ticket) -> TicketBrief:
        """Dev mode without an OpenAI key: use <KEY>.brief.json next to the sample ticket."""
        path = self._settings.sample_tickets_dir / f"{ticket.key}.brief.json"
        if self._settings.dev_mode and path.exists():
            return TicketBrief.model_validate(json.loads(path.read_text(encoding="utf-8")))
        raise AnalysisError(
            "OPENAI_API_KEY is not set and there is no canned brief for this ticket. "
            "Set OPENAI_API_KEY in .env."
        )
