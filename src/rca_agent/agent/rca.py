"""Phase 3: write the RCA from the confirmed culprit and the repository code.

Rules find the candidate code first (`rca_retrieval`). The AI then gets at most
`rca_max_rounds` short rounds to ask for more files or commits, and one final call to write the
RCA. Every call goes through the OpenAI -> NVIDIA provider chain (at most 3 calls in all with the
default settings). Rules check every citation afterwards (`rca_checks`), so a file, line, quote or
commit the model made up is dropped, and confidence is capped by what is really backed.
"""

from __future__ import annotations

import logging
import re

from openai import AsyncOpenAI

from rca_agent.agent.prompts import (
    RCA_EXPLORE_SYSTEM,
    RCA_FINAL_SYSTEM,
    _neutralise,
    format_ticket_for_prompt,
)
from rca_agent.agent.rca_checks import check_report
from rca_agent.agent.rca_markdown import render_markdown
from rca_agent.agent.rca_retrieval import (
    Retrieval,
    excerpt_range,
    extract_keywords,
    gather,
)
from rca_agent.agent.redaction import redact, redact_code
from rca_agent.agent.trace_analysis import _data_block
from rca_agent.config import Settings
from rca_agent.integrations.code_source import CodeSource, CodeSourceError, build_code_source
from rca_agent.llm import AnalysisError, ProviderChain, build_chain
from rca_agent.llm.chain import NO_PROVIDER_MESSAGE
from rca_agent.llm.models import LLMInfo
from rca_agent.models import (
    LLMRCA,
    CodeAction,
    Confidence,
    FileRead,
    LLMCodeStep,
    RCAReport,
    RCARequest,
    Ticket,
)
from rca_agent.textutil import trim_middle

log = logging.getLogger(__name__)

MAX_ACTIONS_PER_ROUND = 4
MAX_FOUND_PATHS = 20
LISTING_CHARS = 4000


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
        retrieval = await gather(source, repos, keywords, ticket.key, self._settings)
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
            applied = await self._apply(
                result.parsed.actions, source, repos, retrieval, found, warnings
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
            for start, end in _merge_ranges(ranges)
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

    async def _apply(
        self,
        actions: list[CodeAction],
        source: CodeSource,
        repos: list[str],
        retrieval: Retrieval,
        found: list[str],
        warnings: list[str],
    ) -> int:
        """Run the AI's requests that are valid. Returns how many changed what the AI can see."""
        if len(actions) > MAX_ACTIONS_PER_ROUND:
            warnings.append(f"Only the first {MAX_ACTIONS_PER_ROUND} requested actions were used.")
        applied = 0
        for action in actions[:MAX_ACTIONS_PER_ROUND]:
            repo, target = action.repo, action.target
            if repo not in repos:
                warnings.append(
                    f"A request for '{target}' in '{repo}' was ignored: that repository is not "
                    "mapped for this project."
                )
                continue
            tree = retrieval.tree.get(repo, [])
            ref = retrieval.refs[repo]
            if action.kind == "find_files":
                fragment = target.strip().lower()
                if fragment:
                    matches = [p for p in tree if fragment in p.lower()][:MAX_FOUND_PATHS]
                    found.append(
                        f"{repo}: {', '.join(matches) or f'(no path contains {fragment})'}"
                    )
                    applied += 1
            elif target not in tree:
                warnings.append(
                    f"A request for '{target}' in '{repo}' was ignored: it is not in the file "
                    "listing."
                )
            elif action.kind == "commits":
                try:
                    commits = await source.recent_commits(repo, ref, target, 5)
                except CodeSourceError:
                    commits = []
                retrieval.commits[(repo, target)] = commits
                applied += 1
            else:
                applied += await self._read(action, source, retrieval, warnings)
        return applied

    async def _read(
        self,
        action: CodeAction,
        source: CodeSource,
        retrieval: Retrieval,
        warnings: list[str],
    ) -> int:
        repo, path = action.repo, action.target
        remaining = self._settings.max_code_total_chars - retrieval.code_chars()
        if remaining <= 0:
            warnings.append(f"The code limit was reached, so '{path}' was not read.")
            return 0
        text = retrieval.store.get(repo, path)
        if text is None:
            try:
                text = await source.read_file(repo, path, retrieval.refs[repo])
            except CodeSourceError:
                text = None
            if text is None:
                warnings.append(f"'{repo}/{path}' could not be read (too big, binary or missing).")
                return 0
            retrieval.store.add(repo, path, retrieval.refs[repo], text)
        excerpt = excerpt_range(text, action.start_line, action.end_line, remaining)
        if excerpt is None:
            warnings.append(f"'{repo}/{path}' did not fit in the code limit.")
            return 0
        if any(
            low <= excerpt.start and excerpt.end <= high
            for low, high in retrieval.sent.get((repo, path), [])
        ):
            return 0  # the AI has already seen those lines
        retrieval.add_excerpt(repo, path, excerpt)
        return 1


# Only these may back a claim about the trace: what the AI itself wrote earlier cannot.
_GROUNDING_KINDS = {"ticket", "engineer context", "hints", "langfuse traces"}


class _Prompts:
    """Builds the masked, fenced prompt text. Secrets are masked once and counted once."""

    def __init__(
        self, settings: Settings, ticket: Ticket, request: RCARequest, retrieval: Retrieval
    ) -> None:
        self.redactions = 0
        self._retrieval = retrieval
        self._cache: dict[tuple[object, ...], tuple[str, str]] = {}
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
            masked = self._mask(("static", kind), text)
            blocks.append(_data_block(kind, masked))
            if kind in _GROUNDING_KINDS:
                grounding.append(masked)
        # The engineer's own words count as grounding; the AI-written 'why' and summary do not.
        grounding.append(self._mask(("static", "notes"), notes, count=False))
        self.static = "\n\n".join(blocks)
        self.trace_text = "\n".join(grounding)

    def message(self, found: list[str], instruction: str) -> str:
        retrieval = self._retrieval
        code: list[str] = []
        for (repo, path), excerpts in retrieval.excerpts.items():
            ref = retrieval.refs.get(repo, "")
            for e in excerpts:
                header = f'kind="code" repo="{_clean(repo)}" path="{_clean(path)}"'
                masked = self._mask(("code", repo, path, e.start, e.end), e.text, code=True)
                code.append(
                    f'<evidence {header} ref="{_clean(ref)}" lines="{e.start}-{e.end}">\n'
                    f"{_neutralise(masked)}\n</evidence>"
                )
        history = [
            f"{repo}/{path}: {c.sha[:12]} {c.date[:10]} {c.author} - {c.message}"
            for (repo, path), commits in retrieval.commits.items()
            for c in commits
        ]
        parts = [
            self.static,
            "Code read so far:\n" + ("\n".join(code) if code else "(nothing matched yet)"),
        ]
        if history:
            parts.append(
                _data_block(
                    "commit history", self._mask(("history", len(history)), "\n".join(history))
                )
            )
        if retrieval.pull_requests:
            parts.append(
                _data_block(
                    "pull requests", self._mask(("prs",), "\n".join(retrieval.pull_requests))
                )
            )
        if found:
            parts.append(
                _data_block(
                    "find_files results", self._mask(("found", len(found)), "\n".join(found))
                )
            )
        parts.append(_data_block("file listing", self._listing()))
        parts.append(instruction)
        return "\n\n".join(parts)

    def _listing(self) -> str:
        lines = []
        for repo, paths in self._retrieval.tree.items():
            cut = " (list was cut)" if repo in self._retrieval.truncated else ""
            lines.append(f"{repo}{cut}:\n" + "\n".join(f"  {p}" for p in paths))
        return self._mask(("listing",), trim_middle("\n".join(lines), LISTING_CHARS), count=False)

    def _mask(
        self, key: tuple[object, ...], text: str, *, count: bool = True, code: bool = False
    ) -> str:
        """Mask `text`. The same `key` is only counted the first time (it is resent each round)."""
        if key in self._cache and self._cache[key][0] == text:
            return self._cache[key][1]
        masked, hits = (redact_code if code else redact)(text)
        if count and key not in self._cache:
            self.redactions += hits
        self._cache[key] = (text, masked)
        return masked


def _clean(value: str) -> str:
    """Keep an attribute value from closing the tag or the quote."""
    return re.sub(r"[<>\"\r\n]+", "'", value)


def _merge_ranges(ranges: list[tuple[int, int]]) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in sorted(ranges):
        if merged and start <= merged[-1][1] + 1:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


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
