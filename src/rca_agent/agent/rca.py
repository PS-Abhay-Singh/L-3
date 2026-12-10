"""Phase 3: write the RCA from the confirmed culprit and the repository code.

Rules find the candidate code first (`rca_retrieval`). The AI then gets at most
`rca_max_rounds` short rounds to ask for more files or commits, and one final call to write the
RCA. Every call goes through the OpenAI -> NVIDIA provider chain (at most 3 calls in all with the
default settings). Rules check every citation afterwards (`rca_checks`), so a file, line, quote or
commit the model made up is dropped, and confidence is capped by what is really backed.
"""

from __future__ import annotations

import logging

from openai import AsyncOpenAI

from rca_agent.agent.code_context import (
    MAX_ACTIONS_PER_ROUND,
    CodeContext,
    apply_actions,
    merge_ranges,
)
from rca_agent.agent.prompts import RCA_EXPLORE_SYSTEM, RCA_FINAL_SYSTEM, format_ticket_for_prompt
from rca_agent.agent.rca_checks import check_report
from rca_agent.agent.rca_markdown import render_markdown
from rca_agent.agent.rca_retrieval import Retrieval, extract_keywords, gather
from rca_agent.agent.trace_analysis import _data_block
from rca_agent.config import Settings
from rca_agent.integrations.code_source import CodeSource, build_code_source
from rca_agent.llm import AnalysisError, ProviderChain, build_chain
from rca_agent.llm.chain import NO_PROVIDER_MESSAGE
from rca_agent.llm.models import LLMInfo
from rca_agent.models import (
    LLMRCA,
    Confidence,
    FileRead,
    LLMCodeStep,
    RCAReport,
    RCARequest,
    Ticket,
)
from rca_agent.textutil import trim_middle

log = logging.getLogger(__name__)


class RCAInputError(Exception):
    """The request cannot be run as asked. The message says what to change."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.status = status


class RCAEngine:
    def __init__(
        self,
        settings: Settings,
        source: CodeSource | None = None,
        client: AsyncOpenAI | None = None,
        chain: ProviderChain | None = None,
    ) -> None:
        self._settings = settings
        self._source = source
        self._chain = chain if chain is not None else build_chain(settings, openai_client=client)

    async def generate(self, ticket: Ticket, request: RCARequest) -> RCAReport:
        # Nothing is fetched and nothing is sent anywhere until these checks pass.
        if not request.allow_code_to_ai:
            raise RCAInputError(
                "Tick the box to allow code excerpts to be sent to an AI provider first.", 400
            )
        source = self._source or build_code_source(self._settings)
        repos = source.repos_for_project(ticket.project)
        if not repos:
            raise RCAInputError(
                f"No repositories are mapped for project '{ticket.project}'. Set PROJECT_REPO_MAP "
                f'in .env, for example {{"{ticket.project}": ["your-repo"]}}.',
                422,
            )
        if not self._chain.configured:
            raise AnalysisError(NO_PROVIDER_MESSAGE)

        keywords = extract_keywords(request.culprit, request.digest, request.hints)
        retrieval = await gather(
            source,
            repos,
            keywords,
            ticket.key,
            self._settings,
            branch=request.branch.strip() or None,
        )
        prompts = _Prompts(self._settings, ticket, request, retrieval)
        warnings = [
            f"The file list of '{repo}' was cut at {self._settings.max_code_listing} files, so "
            "some code was not considered. Give hints (a file or function name) to point at the "
            "right file."
            for repo in retrieval.truncated
        ]
        warnings.extend(retrieval.warnings)
        found: list[str] = []
        infos: list[LLMInfo] = []
        rounds = 0

        for number in range(1, self._settings.rca_max_rounds + 1):
            instruction = (
                f"Round {number} of {self._settings.rca_max_rounds}. Ask for at most "
                f"{MAX_ACTIONS_PER_ROUND} more actions, or say enough."
            )
            result = await self._chain.parse(
                [
                    {"role": "system", "content": RCA_EXPLORE_SYSTEM},
                    {"role": "user", "content": prompts.message(found, instruction)},
                ],
                LLMCodeStep,
            )
            rounds += 1
            infos.append(result.info)
            if result.parsed.enough:
                break
            applied = await apply_actions(
                result.parsed.actions,
                source,
                repos,
                retrieval,
                found,
                warnings,
                self._settings.max_code_total_chars,
            )
            if not applied:
                break

        if not retrieval.sent:
            return self._finish(
                _not_found(repos), retrieval, warnings, prompts.redactions, rounds, infos
            )

        final = await self._chain.parse(
            [
                {"role": "system", "content": RCA_FINAL_SYSTEM},
                {"role": "user", "content": prompts.message(found, "Write the final RCA now.")},
            ],
            LLMRCA,
        )
        infos.append(final.info)
        hypotheses, check_warnings, confidence = check_report(
            final.parsed, retrieval, prompts.trace_text
        )
        ai = final.parsed
        root_cause = ai.root_cause
        if not any(h.code for h in hypotheses):
            root_cause = (
                "Not proven: no code citation could be verified. The AI's unverified claim: "
                + ai.root_cause
            )
        report = RCAReport(
            summary=ai.summary,
            root_cause=root_cause,
            confidence=confidence,
            hypotheses=hypotheses,
            suggested_fix=ai.suggested_fix,
            not_proven=ai.not_proven,
            next_checks=ai.next_checks,
            files_read=[],
            refs=[],
            related_pull_requests=[],
            warnings=[],
            redactions=0,
            rounds=0,
            llm=[],
            markdown="",
        )
        return self._finish(
            report, retrieval, warnings + check_warnings, prompts.redactions, rounds, infos
        )

    def _finish(
        self,
        report: RCAReport,
        retrieval: Retrieval,
        warnings: list[str],
        redactions: int,
        rounds: int,
        infos: list[LLMInfo],
    ) -> RCAReport:
        files_read = [
            FileRead(
                repo=repo,
                path=path,
                ref=retrieval.store.ref(repo, path) or retrieval.refs.get(repo, ""),
                start_line=start,
                end_line=end,
            )
            for (repo, path), ranges in sorted(retrieval.sent.items())
            for start, end in merge_ranges(ranges)
        ]
        refs = [
            f"{repo}@{ref}@{(retrieval.heads.get(repo) or 'unknown')[:7]}"
            for repo, ref in retrieval.refs.items()
        ]
        done = report.model_copy(
            update={
                "files_read": files_read,
                "refs": refs,
                "related_pull_requests": retrieval.pull_requests,
                "warnings": warnings,
                "redactions": redactions,
                "rounds": rounds,
                "llm": infos,
            }
        )
        return done.model_copy(update={"markdown": render_markdown(done)})


# Only these may back a claim about the trace: what the AI itself wrote earlier cannot.
_GROUNDING_KINDS = {"ticket", "engineer context", "hints", "langfuse traces"}


class _Prompts:
    """Builds the masked, fenced prompt text. Secrets are masked once and counted once."""

    def __init__(
        self, settings: Settings, ticket: Ticket, request: RCARequest, retrieval: Retrieval
    ) -> None:
        self._context = CodeContext(retrieval)
        culprit = request.culprit
        notes = "\n".join(f"- {note}" for note in culprit.engineer_notes) or "(none)"
        pieces = {
            "ticket": format_ticket_for_prompt(ticket, settings),
            "confirmed culprit": (
                f"Stage: {culprit.stage}\nWhy: {culprit.why}\nConfidence: {culprit.confidence}\n"
                f"Step ids: {', '.join(culprit.observation_ids) or '(none)'}\n"
                f"Sessions: {', '.join(culprit.session_ids) or '(none)'}\n"
                f"Engineer notes:\n{notes}"
            ),
            "engineer context": request.context or "(none)",
            "hints": request.hints or "(none)",
            "analysis summary": request.summary or "(none)",
            "langfuse traces": trim_middle(request.digest, settings.max_trace_chars),
        }
        blocks: list[str] = []
        grounding: list[str] = []
        for kind, text in pieces.items():
            masked = self._context.mask(("static", kind), text)
            blocks.append(_data_block(kind, masked))
            if kind in _GROUNDING_KINDS:
                grounding.append(masked)
        # The engineer's own words count as grounding; the AI-written 'why' and summary do not.
        grounding.append(self._context.mask(("static", "notes"), notes, count=False))
        self.static = "\n\n".join(blocks)
        self.trace_text = "\n".join(grounding)

    @property
    def redactions(self) -> int:
        return self._context.redactions

    def message(self, found: list[str], instruction: str) -> str:
        return "\n\n".join([self.static, *self._context.parts(found), instruction])


def _not_found(repos: list[str]) -> RCAReport:
    names = ", ".join(repos)
    confidence: Confidence = "low"
    return RCAReport(
        summary=f"No code that matches the confirmed culprit was found in {names}.",
        root_cause="Not determined: no relevant code could be read, so no cause is claimed.",
        confidence=confidence,
        hypotheses=[],
        suggested_fix="Point the analysis at the right code first, then generate the RCA again.",
        not_proven=[f"Whether the problem is in the code of {names}."],
        next_checks=[
            "Add hints (a file or function name) and generate the RCA again.",
            "Check that PROJECT_REPO_MAP lists the repository that runs the traced agent.",
        ],
        files_read=[],
        refs=[],
        related_pull_requests=[],
        warnings=[],
        redactions=0,
        rounds=0,
        llm=[],
        markdown="",
    )
