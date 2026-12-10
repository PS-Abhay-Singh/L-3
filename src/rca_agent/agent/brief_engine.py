"""Phase 1 from the code: write the ticket brief from the working branch's real source.

Rules find the candidate code from the ticket's own words (`rca_retrieval.gather`, pinned to the
branch's commit). The AI then gets at most `rca_max_rounds` short rounds to ask for more files, and
one final call to write the brief. Rules check every citation afterwards (`brief_checks`), so a
file, line, quote or search term that is not in the code that was read is dropped. A brief with no
verified code claim is marked "Not checked against the code".
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import OrderedDict

from openai import AsyncOpenAI

from rca_agent.agent.brief_checks import check_brief
from rca_agent.agent.code_context import (
    MAX_ACTIONS_PER_ROUND,
    CodeContext,
    apply_actions,
    merge_ranges,
)
from rca_agent.agent.prompts import (
    BRIEF_EXPLORE_SYSTEM,
    BRIEF_FINAL_SYSTEM,
    format_ticket_for_prompt,
)
from rca_agent.agent.rca import RCAInputError
from rca_agent.agent.rca_retrieval import Retrieval, gather, split_words
from rca_agent.agent.trace_analysis import _data_block
from rca_agent.config import Settings
from rca_agent.integrations.code_source import CodeSource, build_code_source
from rca_agent.llm import AnalysisError, ProviderChain, build_chain
from rca_agent.llm.chain import NO_PROVIDER_MESSAGE
from rca_agent.models import (
    BriefRequest,
    CodeBriefResponse,
    FileRead,
    LLMCodeBrief,
    LLMCodeStep,
    Ticket,
)

CACHE_SIZE = 50
_BACKTICKED = re.compile(r"`([^`\n]{2,120})`")
_FILE_NAME = re.compile(r"[\w./-]+\.(?:py|js|ts|tsx|jsx|java|go|rb|php|cs|kt|sql|yaml|yml|json)\b")
_IDENTIFIER = re.compile(r"\b[a-z]+(?:_[a-z0-9]+)+\b|\b[A-Z][a-z0-9]+(?:[A-Z][a-z0-9]+)+\b")
_QUOTED = re.compile(r"[\"']([^\"'\n]{4,120})[\"']")
_MAX_TEXT = 20_000


def ticket_keywords(ticket: Ticket, hints: str) -> dict[str, int]:
    """Word -> weight from the ticket's own words. Highest weight wins.

    Identifiers, file names and backticked names the engineer wrote count most (5), then the
    title (4), error text in quotes (4) and the description and comments (3). Hints win (6).
    """
    weights: dict[str, int] = {}

    def add(text: str, weight: int) -> None:
        for word in split_words(text):
            weights[word] = max(weights.get(word, 0), weight)

    body = "\n".join([ticket.description, *(c.body for c in ticket.comments)])[:_MAX_TEXT]
    add(ticket.title, 4)
    add(body, 3)
    for text in (ticket.title, body):
        for found in _BACKTICKED.findall(text):
            add(found, 5)
        for found in _FILE_NAME.findall(text):
            add(found, 5)
        for found in _IDENTIFIER.findall(text):
            add(found, 5)
        for found in _QUOTED.findall(text):
            add(found, 4)
    add(hints, 6)
    return weights


class BriefCache:
    """Finished briefs, so clicking Analyze again on the same ticket and commit costs nothing."""

    def __init__(self, size: int = CACHE_SIZE) -> None:
        self._size = size
        self._items: OrderedDict[str, CodeBriefResponse] = OrderedDict()

    def get(self, key: str) -> CodeBriefResponse | None:
        hit = self._items.get(key)
        if hit is None:
            return None
        self._items.move_to_end(key)
        return hit.model_copy(deep=True)

    def put(self, key: str, value: CodeBriefResponse) -> None:
        self._items[key] = value.model_copy(deep=True)
        self._items.move_to_end(key)
        while len(self._items) > self._size:
            self._items.popitem(last=False)

    def clear(self) -> None:
        self._items.clear()


class BriefEngine:
    def __init__(
        self,
        settings: Settings,
        source: CodeSource | None = None,
        client: AsyncOpenAI | None = None,
        chain: ProviderChain | None = None,
        cache: BriefCache | None = None,
    ) -> None:
        self._settings = settings
        self._source = source
        self._chain = chain if chain is not None else build_chain(settings, openai_client=client)
        self._cache = cache if cache is not None else BriefCache()

    async def generate(self, ticket: Ticket, request: BriefRequest) -> CodeBriefResponse:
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

        branch = request.branch.strip() or None
        keywords = ticket_keywords(ticket, request.hints)
        retrieval = await gather(source, repos, keywords, ticket.key, self._settings, branch=branch)
        key = _cache_key(ticket, request, retrieval)
        cached = self._cache.get(key)
        if cached is not None:
            return cached

        context = CodeContext(retrieval)
        header = _data_block("code version", context.mask(("version",), _version_text(retrieval)))
        static = "\n\n".join(
            [
                _data_block(
                    "ticket",
                    context.mask(("ticket",), format_ticket_for_prompt(ticket, self._settings)),
                ),
                _data_block("hints", context.mask(("hints",), request.hints or "(none)")),
                header,
            ]
        )
        warnings = [
            f"The file list of '{repo}' was cut at {self._settings.max_code_listing} files, so "
            "some code was not considered. Give hints (a file or function name) to point at the "
            "right file."
            for repo in retrieval.truncated
        ]
        warnings.extend(retrieval.warnings)
        found: list[str] = []
        rounds = 0

        def message(instruction: str) -> str:
            return "\n\n".join([static, *context.parts(found), instruction])

        for number in range(1, self._settings.rca_max_rounds + 1):
            step = await self._chain.parse(
                [
                    {"role": "system", "content": BRIEF_EXPLORE_SYSTEM},
                    {
                        "role": "user",
                        "content": message(
                            f"Round {number} of {self._settings.rca_max_rounds}. Ask for at most "
                            f"{MAX_ACTIONS_PER_ROUND} more actions, or say enough."
                        ),
                    },
                ],
                LLMCodeStep,
            )
            rounds += 1
            if step.parsed.enough:
                break
            applied = await apply_actions(
                step.parsed.actions,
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
            raise RCAInputError(
                "No code on "
                + (", ".join(f"{r}@{b}" for r, b in retrieval.refs.items()) or "the branch")
                + " matched this ticket. Add hints (a file, function or log message from the "
                "ticket) and try again, or untick 'Use the code' for a ticket-only brief.",
                422,
            )

        final = await self._chain.parse(
            [
                {"role": "system", "content": BRIEF_FINAL_SYSTEM},
                {"role": "user", "content": message("Write the brief now.")},
            ],
            LLMCodeBrief,
        )
        checked = check_brief(final.parsed, retrieval)
        ai = final.parsed
        response = CodeBriefResponse(
            problem=checked.problem,
            expected_solution=checked.expected_solution,
            known_facts=ai.known_facts,
            unknowns=ai.unknowns,
            evidence_needed=checked.evidence_needed,
            llm=final.info,
            mode="code",
            refs=_refs(retrieval),
            files_read=_files_read(retrieval),
            code_facts=checked.code_facts,
            evidence_refs=checked.evidence_refs,
            warnings=warnings + checked.warnings,
            redactions=context.redactions,
            rounds=rounds,
        )
        self._cache.put(key, response)
        return response


def _refs(retrieval: Retrieval) -> list[str]:
    return [
        f"{repo}@{ref}@{(retrieval.heads.get(repo) or 'unknown')[:7]}"
        for repo, ref in retrieval.refs.items()
    ]


def _version_text(retrieval: Retrieval) -> str:
    return "Code was read from: " + ", ".join(_refs(retrieval))


def _files_read(retrieval: Retrieval) -> list[FileRead]:
    return [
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


def _cache_key(ticket: Ticket, request: BriefRequest, retrieval: Retrieval) -> str:
    material = {
        "ticket": [ticket.key, ticket.title, ticket.description],
        "comments": [[c.author, c.created, c.body] for c in ticket.comments],
        "hints": request.hints,
        "versions": sorted(
            (repo, retrieval.heads.get(repo) or ref) for repo, ref in retrieval.refs.items()
        ),
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode("utf-8")).hexdigest()
