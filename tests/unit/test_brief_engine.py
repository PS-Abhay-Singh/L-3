"""The code-grounded brief: branch, consent, retrieval, checks, cache, masking."""

from __future__ import annotations

from typing import Any

import pytest

from rca_agent.agent.brief_engine import BriefCache, BriefEngine, ticket_keywords
from rca_agent.agent.rca import RCAInputError
from rca_agent.config import Settings
from rca_agent.integrations.code_source import BranchInfo, CodeSourceError, CommitInfo
from rca_agent.llm import AnalysisError, ProviderChain
from rca_agent.models import (
    BriefRequest,
    CodeAction,
    CodeCitation,
    CodeFact,
    LLMCodeBrief,
    LLMCodeStep,
    LLMEvidenceItem,
    Ticket,
)

BRANCH = "backup/prod/from-2026-11-18"
GATE = "supervisor/gates/company_resolution.py"
CODE = (
    "import logging\n"
    "log = logging.getLogger(__name__)\n"
    "API_KEY = 'sk-abcdefghijklmnopqrstuvwxyz123456'\n"
    "\n"
    "def resolve_company(matches):\n"
    "    log.info('company resolved: %s', matches)\n"
    "    return [m['parent_id'] for m in matches]\n"
)
TICKET = Ticket(
    key="AI-101",
    title="Agent answered about the wrong company",
    description="It did not ask which Acme. See `resolve_company` in company_resolution.py.",
    project="AI",
)
SETTINGS = Settings(_env_file=None, dev_mode=True, code_branch=BRANCH)  # type: ignore[call-arg]


class FakeSource:
    name = "sample"

    def __init__(self, files: dict[str, dict[str, str]] | None = None) -> None:
        # repo -> {path: text}; every repo has the working branch except those in `without`.
        self.files = files if files is not None else {"ai-supervisor": {GATE: CODE}}
        self.without: set[str] = set()
        self.calls: list[tuple[str, str, str]] = []

    def repos_for_project(self, project: str) -> list[str]:
        return list(self.files)

    async def default_ref(self, repo: str) -> str:
        self.calls.append(("default_ref", repo, ""))
        return "main"

    async def head_commit(self, repo: str, ref: str) -> str | None:
        return "headdefault0"

    async def resolve_ref(self, repo: str, branch: str) -> tuple[str, str | None]:
        if repo in self.without:
            raise CodeSourceError(f"Branch '{branch}' was not found in repository '{repo}'.")
        return branch, "abc1234567890def"

    async def list_branches(self, repo: str, query: str, limit: int) -> list[BranchInfo]:
        return []

    async def list_files(self, repo: str, ref: str) -> tuple[list[str], bool]:
        self.calls.append(("list_files", repo, ref))
        return list(self.files[repo]), False

    async def read_file(self, repo: str, path: str, ref: str) -> str | None:
        self.calls.append(("read_file", repo, ref))
        return self.files[repo].get(path)

    async def recent_commits(
        self, repo: str, ref: str, path: str | None, limit: int = 5
    ) -> list[CommitInfo]:
        return []

    async def find_pull_requests(self, repo: str, ticket_key: str) -> list[str]:
        return []

    async def aclose(self) -> None:
        return None


class Scripted:
    name = "openai"
    supports_vision = False

    def __init__(self, script: list[Any]) -> None:
        self.script = list(script)
        self.prompts: list[str] = []
        self.schemas: list[str] = []

    async def parse(self, messages: Any, schema: Any) -> Any:
        self.prompts.append(messages[-1]["content"])
        self.schemas.append(schema.__name__)
        return self.script.pop(0)

    async def read_image(self, image_b64: str, mime: str) -> str:  # pragma: no cover
        raise AssertionError


def cite(start: int = 6, end: int = 6, quote: str = "company resolved") -> CodeCitation:
    return CodeCitation(
        repo="ai-supervisor", path=GATE, start_line=start, end_line=end, quote=quote
    )


def final_brief(*, citation: CodeCitation | None = None) -> LLMCodeBrief:
    citation = citation or cite()
    return LLMCodeBrief(
        problem="The gate merges every match into one company.",
        expected_solution="It should ask which company is meant when there are several.",
        known_facts=["Per the ticket: it did not ask which Acme."],
        code_facts=[CodeFact(statement="The gate logs each resolved match.", code=[citation])],
        unknowns=["Which Acme the user meant."],
        evidence_needed=[
            LLMEvidenceItem(
                item="Logs of the company gate",
                why="Shows how many matches it resolved.",
                steps=["Search the logs for the message below."],
                search_for=["company resolved"],
                code=[citation],
            )
        ],
    )


def enough() -> LLMCodeStep:
    return LLMCodeStep(enough=True, actions=[])


def engine(source: FakeSource, provider: Scripted, cache: BriefCache | None = None) -> BriefEngine:
    return BriefEngine(
        SETTINGS, source=source, chain=ProviderChain([provider]), cache=cache or BriefCache()
    )


def request(**overrides: Any) -> BriefRequest:
    base: dict[str, Any] = {"use_code": True, "allow_code_to_ai": True, "branch": BRANCH}
    base.update(overrides)
    return BriefRequest(**base)


# --- keywords -----------------------------------------------------------------------------


def test_ticket_keywords_favour_identifiers_file_names_and_hints() -> None:
    words = ticket_keywords(TICKET, "retry_policy")
    assert words["resolve"] >= 5 and words["company"] >= 5  # `resolve_company` in backticks
    assert words["resolution"] >= 5  # company_resolution.py
    assert words["retry"] == 6 and words["policy"] == 6  # hints win
    assert words["answered"] >= 3  # plain title words still count


# --- refusals ------------------------------------------------------------------------------


async def test_nothing_is_read_or_sent_without_consent() -> None:
    source, provider = FakeSource(), Scripted([])
    with pytest.raises(RCAInputError) as err:
        await engine(source, provider).generate(TICKET, request(allow_code_to_ai=False))
    assert err.value.status == 400 and source.calls == [] and provider.prompts == []


async def test_no_mapped_repository_is_a_clear_error() -> None:
    with pytest.raises(RCAInputError, match="PROJECT_REPO_MAP") as err:
        await engine(FakeSource({}), Scripted([])).generate(TICKET, request())
    assert err.value.status == 422


async def test_no_provider_configured_is_an_error_before_code_is_read() -> None:
    source = FakeSource()
    empty = BriefEngine(SETTINGS, source=source, chain=ProviderChain([]), cache=BriefCache())
    with pytest.raises(AnalysisError):
        await empty.generate(TICKET, request())
    assert source.calls == []


async def test_a_branch_that_no_repo_has_is_an_error_and_never_reads_another_branch() -> None:
    source = FakeSource()
    source.without = {"ai-supervisor"}
    with pytest.raises(CodeSourceError, match="was not found"):
        await engine(source, Scripted([])).generate(TICKET, request())
    assert not any(
        verb in {"default_ref", "list_files", "read_file"} for verb, _, _ in source.calls
    )


async def test_when_no_code_matches_the_ticket_it_says_so_and_does_not_guess() -> None:
    source = FakeSource({"ai-supervisor": {"misc/other.py": "x = 1\n"}})
    provider = Scripted([enough()])
    with pytest.raises(RCAInputError, match="hints") as err:
        await engine(source, provider).generate(TICKET, request(hints=""))
    assert err.value.status == 422 and provider.schemas == ["LLMCodeStep"]  # no final brief call


# --- the brief -----------------------------------------------------------------------------


async def test_the_brief_is_written_from_the_branch_code_at_its_commit() -> None:
    source, provider = FakeSource(), Scripted([enough(), final_brief()])
    brief = await engine(source, provider).generate(TICKET, request())
    assert brief.mode == "code"
    assert brief.refs == [f"ai-supervisor@{BRANCH}@abc1234"]
    assert [(f.path, f.start_line > 0) for f in brief.files_read] == [(GATE, True)]
    assert brief.problem.startswith("The gate merges") and not brief.problem.startswith("Not")
    assert [f.statement for f in brief.code_facts] == ["The gate logs each resolved match."]
    assert brief.evidence_refs[0].search_for == ["company resolved"]
    assert brief.evidence_needed[0].item == "Logs of the company gate"
    assert brief.known_facts == ["Per the ticket: it did not ask which Acme."]
    assert provider.schemas == ["LLMCodeStep", "LLMCodeBrief"]
    reads = {ref for verb, _, ref in source.calls if verb in {"list_files", "read_file"}}
    assert reads == {"abc1234567890def"}  # by commit, never by the moving branch name
    assert "default_ref" not in {verb for verb, _, _ in source.calls}
    assert "company resolved" in provider.prompts[-1] and BRANCH in provider.prompts[-1]


async def test_the_engineers_hints_reach_the_prompt() -> None:
    provider = Scripted([enough(), final_brief()])
    await engine(FakeSource(), provider).generate(TICKET, request(hints="look at resolve_company"))
    assert "look at resolve_company" in provider.prompts[0]


async def test_secrets_in_code_are_masked_before_they_reach_the_ai() -> None:
    provider = Scripted([enough(), final_brief()])
    brief = await engine(FakeSource(), provider).generate(TICKET, request())
    assert all("sk-abcdefghijklmnopqrstuvwxyz123456" not in p for p in provider.prompts)
    assert brief.redactions >= 1


async def test_a_citation_the_code_does_not_support_marks_the_brief_not_checked() -> None:
    bad = cite(start=1, end=2, quote="this text is nowhere in those lines")
    provider = Scripted([enough(), final_brief(citation=bad)])
    brief = await engine(FakeSource(), provider).generate(TICKET, request())
    assert brief.code_facts == []
    assert brief.problem.startswith("Not checked against the code")
    assert any("quote" in w for w in brief.warnings)


async def test_a_repo_without_the_branch_is_skipped_with_a_warning() -> None:
    source = FakeSource({"ai-supervisor": {GATE: CODE}, "old-repo": {GATE: CODE}})
    source.without = {"old-repo"}
    brief = await engine(source, Scripted([enough(), final_brief()])).generate(TICKET, request())
    assert any("old-repo" in w for w in brief.warnings)
    assert all("old-repo" not in ref for ref in brief.refs)


async def test_the_ai_can_ask_for_more_lines_before_it_writes_the_brief() -> None:
    ask = LLMCodeStep(
        enough=False,
        actions=[
            CodeAction(
                kind="read_file",
                repo="ai-supervisor",
                target="misc/helpers.py",
                start_line=0,
                end_line=0,
                why="see the helper the gate calls",
            )
        ],
    )
    helper = "def helper():\n    return 1\n"
    source = FakeSource({"ai-supervisor": {GATE: CODE, "misc/helpers.py": helper}})
    provider = Scripted([ask, enough(), final_brief()])
    brief = await engine(source, provider).generate(TICKET, request())
    assert brief.rounds == 2 and provider.schemas == ["LLMCodeStep", "LLMCodeStep", "LLMCodeBrief"]
    assert "def helper()" in provider.prompts[-1]  # the extra file was read and shown


# --- cache ---------------------------------------------------------------------------------


async def test_the_same_ticket_and_commit_is_not_sent_to_the_ai_twice() -> None:
    provider = Scripted([enough(), final_brief()])
    shared = BriefCache()
    first = await engine(FakeSource(), provider, shared).generate(TICKET, request())
    second = await engine(FakeSource(), provider, shared).generate(TICKET, request())
    assert second == first and len(provider.prompts) == 2  # the second call used no AI call


async def test_a_changed_ticket_or_hint_is_a_new_brief() -> None:
    provider = Scripted([enough(), final_brief(), enough(), final_brief()])
    shared = BriefCache()
    await engine(FakeSource(), provider, shared).generate(TICKET, request())
    changed = TICKET.model_copy(update={"description": TICKET.description + " More detail."})
    await engine(FakeSource(), provider, shared).generate(changed, request())
    assert len(provider.prompts) == 4


async def test_clearing_the_cache_forces_a_new_brief() -> None:
    provider = Scripted([enough(), final_brief(), enough(), final_brief()])
    shared = BriefCache()
    await engine(FakeSource(), provider, shared).generate(TICKET, request())
    shared.clear()
    await engine(FakeSource(), provider, shared).generate(TICKET, request())
    assert len(provider.prompts) == 4
