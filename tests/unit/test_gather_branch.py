"""gather() reads the chosen branch, pinned to the commit it pointed to at the start."""

from __future__ import annotations

import pytest

from rca_agent.agent.rca_retrieval import gather
from rca_agent.config import Settings
from rca_agent.integrations.code_source import BranchInfo, CodeSourceError, CommitInfo

BRANCH = "backup/prod/from-2026-11-18"
CODE = "def resolve_company(matches):\n    return matches\n"
KEYWORDS = {"company": 5, "resolution": 5}


class BranchSource:
    name = "sample"

    def __init__(self, branches: dict[str, dict[str, str]]) -> None:
        self.branches = branches  # repo -> branches it has (names only matter here)
        self.calls: list[tuple[str, str, str]] = []  # (verb, repo, ref)

    def repos_for_project(self, project: str) -> list[str]:
        return list(self.branches)

    async def default_ref(self, repo: str) -> str:
        self.calls.append(("default_ref", repo, ""))
        return "main"

    async def head_commit(self, repo: str, ref: str) -> str | None:
        return "headdefault0"

    async def resolve_ref(self, repo: str, branch: str) -> tuple[str, str | None]:
        if branch not in self.branches[repo]:
            raise CodeSourceError(f"Branch '{branch}' was not found in repository '{repo}'.")
        return branch, self.branches[repo][branch]

    async def list_branches(self, repo: str, query: str, limit: int) -> list[BranchInfo]:
        return []

    async def list_files(self, repo: str, ref: str) -> tuple[list[str], bool]:
        self.calls.append(("list_files", repo, ref))
        return ["pkg/company_resolution.py"], False

    async def read_file(self, repo: str, path: str, ref: str) -> str | None:
        self.calls.append(("read_file", repo, ref))
        return CODE

    async def recent_commits(
        self, repo: str, ref: str, path: str | None, limit: int = 5
    ) -> list[CommitInfo]:
        self.calls.append(("recent_commits", repo, ref))
        return []

    async def find_pull_requests(self, repo: str, ticket_key: str) -> list[str]:
        return []

    async def aclose(self) -> None:
        return None


def settings(**extra: object) -> Settings:
    return Settings(_env_file=None, dev_mode=True, **extra)  # type: ignore[call-arg]


async def test_a_requested_branch_is_read_at_its_commit() -> None:
    source = BranchSource({"r": {BRANCH: "abc1234567890"}})
    result = await gather(source, ["r"], KEYWORDS, "AI-1", settings(), branch=BRANCH)
    assert result.refs == {"r": BRANCH} and result.heads == {"r": "abc1234567890"}
    assert result.read_ref("r") == "abc1234567890"
    refs = {ref for verb, _, ref in source.calls if verb in {"list_files", "read_file"}}
    assert refs == {"abc1234567890"}  # every read is by commit, not by the moving branch name
    assert ("default_ref", "r", "") not in source.calls  # the default branch is never touched


async def test_the_branch_comes_from_the_settings_when_the_request_has_none() -> None:
    source = BranchSource({"r": {BRANCH: "abc1234567890"}})
    result = await gather(source, ["r"], KEYWORDS, "AI-1", settings(code_branch=BRANCH))
    assert result.refs == {"r": BRANCH}


async def test_without_any_branch_the_default_branch_is_read_as_before() -> None:
    source = BranchSource({"r": {BRANCH: "abc1234567890"}})
    result = await gather(source, ["r"], KEYWORDS, "AI-1", settings())
    assert result.refs == {"r": "main"} and result.read_ref("r") == "main"


async def test_a_repo_without_the_branch_is_skipped_with_a_warning() -> None:
    source = BranchSource({"has": {BRANCH: "abc1234567890"}, "lacks": {"main": "x"}})
    result = await gather(source, ["has", "lacks"], KEYWORDS, "AI-1", settings(), branch=BRANCH)
    assert list(result.refs) == ["has"]
    assert any("lacks" in w and BRANCH in w for w in result.warnings)
    assert not any(repo == "lacks" and verb == "read_file" for verb, repo, _ in source.calls)


async def test_no_repo_with_the_branch_is_an_error_and_never_falls_back() -> None:
    source = BranchSource({"r": {"main": "x"}})
    with pytest.raises(CodeSourceError, match="was not found"):
        await gather(source, ["r"], KEYWORDS, "AI-1", settings(), branch=BRANCH)
    assert not any(
        verb in {"default_ref", "list_files", "read_file"} for verb, _, _ in source.calls
    )


async def test_a_source_that_cannot_name_a_commit_reads_by_branch_name() -> None:
    source = BranchSource({"r": {BRANCH: ""}})  # e.g. the sample source: no commit
    result = await gather(source, ["r"], KEYWORDS, "AI-1", settings(), branch=BRANCH)
    assert result.read_ref("r") == BRANCH
