from __future__ import annotations

from pathlib import Path

import pytest

from rca_agent.agent.rca_retrieval import (
    FileStore,
    extract_keywords,
    gather,
    make_excerpts,
    score_path,
    split_words,
)
from rca_agent.agent.trace_timeline import build_timelines, render_timeline
from rca_agent.config import Settings
from rca_agent.integrations.code_source import CodeSourceError, CommitInfo
from rca_agent.models import ConfirmedCulprit

FIXTURE = Path(__file__).resolve().parents[1] / "fixtures" / "langfuse_pipeline.json"
DIGEST = render_timeline(
    build_timelines(FIXTURE.read_text(encoding="utf-8"))[0], max_steps=50, value_chars=200
)
CULPRIT = ConfirmedCulprit(
    stage="company resolution",
    observation_ids=["aaaaaaaaaaaaaaa2"],  # gate.company_resolution
    why="ids repeat",
    confidence="medium",
    check_next=[],
    session_ids=[],
    engineer_notes=[],
)
SETTINGS = Settings(_env_file=None, dev_mode=True)  # type: ignore[call-arg]


# --- keywords -----------------------------------------------------------------------------


def test_split_words_handles_snake_camel_and_dots() -> None:
    assert split_words("gate.company_resolution") == ["gate", "company", "resolution"]
    assert split_words("resolveCompanyId") == ["resolve", "company"]  # "Id" is too short
    assert split_words("a_b the 1234 with") == []  # short, stopwords and numbers dropped


def test_keywords_come_from_stage_steps_facts_and_rules() -> None:
    kw = extract_keywords(CULPRIT, DIGEST, "")
    assert kw["company"] == 5 and kw["resolution"] == 5  # the confirmed stage
    assert kw["gate"] >= 4  # the cited step is gate.company_resolution
    assert kw["candidate"] >= 3  # entity_resolution_candidate_ids shares "resolution"
    assert kw["recency"] >= 2 and kw["resolve"] >= 2  # resolve_recency is a WARNING step
    assert "aaaaaaaaaaaaaaa2" not in kw


def test_hints_get_the_highest_weight() -> None:
    kw = extract_keywords(CULPRIT, DIGEST, "look at resolve_company in company_resolution.py")
    assert kw["company"] == 6 and kw["resolve"] == 6 and kw["resolution"] == 6


def test_keywords_survive_an_empty_digest() -> None:
    assert extract_keywords(CULPRIT, "", "")["company"] == 5


# --- scoring and excerpts -----------------------------------------------------------------


def test_path_with_more_keyword_words_scores_higher() -> None:
    kw = {"company": 5, "resolution": 5, "planner": 1}
    assert score_path("supervisor/gates/company_resolution.py", kw) == 10
    assert score_path("supervisor/planner.py", kw) == 1
    assert score_path("supervisor/formatter.py", kw) == 0


CODE = "\n".join(
    [f"# filler line {i}" for i in range(1, 60)]
    + [
        "def resolve_company(matches):",
        "    ids = [m['parent_id'] for m in matches]",
        "    return ids",
    ]
    + [f"# more filler {i}" for i in range(1, 60)]
)


def test_excerpt_is_numbered_around_the_hit_and_includes_the_definition() -> None:
    kw = {"resolve": 5, "company": 5}
    [excerpt] = make_excerpts(CODE, kw, window=10, max_chars=5000)
    assert excerpt.start <= 60 <= excerpt.end and excerpt.end - excerpt.start <= 12
    assert "  60| def resolve_company(matches):" in excerpt.text
    assert "filler" in excerpt.text  # context around the hit


def test_overlapping_windows_merge_and_budget_is_respected() -> None:
    code = "\n".join(
        ["def resolve_company():", "    pass", "def resolve_company_again():", "    pass"]
        + [f"x = {i}" for i in range(200)]
    )
    kw = {"resolve": 5, "company": 5}
    excerpts = make_excerpts(code, kw, window=6, max_chars=5000)
    assert len(excerpts) == 1 and excerpts[0].start == 1
    small = make_excerpts(code, kw, window=6, max_chars=120)
    assert sum(len(e.text) for e in small) <= 120 + 200  # a window is cut to the budget


def test_no_hit_or_no_budget_gives_no_excerpt() -> None:
    assert make_excerpts("print('x')\n", {"company": 5}, window=10, max_chars=500) == []
    assert make_excerpts(CODE, {"company": 5}, window=10, max_chars=0) == []


def test_file_store_slices_and_counts_lines() -> None:
    store = FileStore()
    store.add("r", "a.py", "main", "one\ntwo\nthree\n")
    assert store.line_count("r", "a.py") == 3
    assert store.slice("r", "a.py", 2, 3) == "two\nthree"
    assert store.get("r", "nope.py") is None and store.line_count("r", "nope.py") == 0


# --- gather -------------------------------------------------------------------------------


class FakeSource:
    name = "sample"

    def __init__(
        self,
        repos: dict[str, dict[str, str]],
        *,
        truncated: bool = False,
        failing: set[str] | None = None,
    ) -> None:
        self.repos = repos
        self.truncated = truncated
        self.failing = failing or set()
        self.reads: list[tuple[str, str]] = []

    def repos_for_project(self, project: str) -> list[str]:
        return list(self.repos)

    async def default_ref(self, repo: str) -> str:
        return "main"

    async def head_commit(self, repo: str, ref: str) -> str | None:
        return "abc1234567"

    async def list_files(self, repo: str, ref: str) -> tuple[list[str], bool]:
        return list(self.repos[repo]), self.truncated

    async def read_file(self, repo: str, path: str, ref: str) -> str | None:
        self.reads.append((repo, path))
        if path in self.failing:
            raise CodeSourceError("boom")
        return self.repos[repo].get(path)

    async def recent_commits(
        self, repo: str, ref: str, path: str | None, limit: int = 5
    ) -> list[CommitInfo]:
        return [CommitInfo("deadbeef01", "2026-11-30", "dev", f"touch {path}")]

    async def find_pull_requests(self, repo: str, ticket_key: str) -> list[str]:
        return [f"#1 {ticket_key} fix (OPEN)"]

    async def aclose(self) -> None:
        return None


RESOLVER = "def resolve_company(matches):\n    return [m['parent_id'] for m in matches]\n"


async def test_gather_picks_the_matching_file_and_collects_context() -> None:
    source = FakeSource(
        {
            "repo-a": {
                "supervisor/gates/company_resolution.py": RESOLVER,
                "supervisor/formatter.py": "def format_answer(chunks):\n    return ''\n",
                "README.md": "# docs\n",
            }
        }
    )
    kw = extract_keywords(CULPRIT, DIGEST, "")
    result = await gather(source, ["repo-a"], kw, "AI-101", SETTINGS)
    key = ("repo-a", "supervisor/gates/company_resolution.py")
    assert key in result.excerpts and "parent_id" in result.excerpts[key][0].text
    assert ("repo-a", "supervisor/formatter.py") not in result.excerpts
    assert result.store.get(*key) == RESOLVER
    assert result.refs == {"repo-a": "main"} and result.heads == {"repo-a": "abc1234567"}
    assert result.commits[key][0].sha == "deadbeef01"
    assert result.pull_requests == ["repo-a: #1 AI-101 fix (OPEN)"]
    assert result.tree["repo-a"] and result.truncated == []


async def test_gather_never_fetches_more_than_the_cap() -> None:
    files = {f"pkg/company_resolution_{i}.py": RESOLVER for i in range(40)}
    source = FakeSource({"r": files})
    result = await gather(source, ["r"], {"company": 5, "resolution": 5}, "AI-1", SETTINGS)
    assert len(source.reads) <= 12 and len(result.excerpts) <= 6


async def test_gather_skips_a_failing_file_and_flags_truncation() -> None:
    source = FakeSource(
        {"r": {"a/company.py": RESOLVER, "b/company_resolution.py": RESOLVER}},
        truncated=True,
        failing={"a/company.py"},
    )
    result = await gather(source, ["r"], {"company": 5, "resolution": 5}, "AI-1", SETTINGS)
    assert ("r", "b/company_resolution.py") in result.excerpts
    assert ("r", "a/company.py") not in result.excerpts
    assert result.truncated == ["r"]


async def test_gather_with_nothing_relevant_or_an_empty_repo() -> None:
    source = FakeSource({"r": {"x/other.py": "x = 1\n"}, "empty": {}})
    result = await gather(source, ["r", "empty"], {"company": 5}, "AI-1", SETTINGS)
    assert result.excerpts == {} and source.reads == []
    assert result.tree == {"r": ["x/other.py"], "empty": []}


async def test_gather_keeps_the_excerpt_budget() -> None:
    big = "\n".join(f"def company_{i}(): pass" for i in range(500))
    source = FakeSource({"r": {"company_a.py": big, "company_b.py": big}})
    tight = SETTINGS.model_copy(update={"max_code_chars": 3000})
    result = await gather(source, ["r"], {"company": 5}, "AI-1", tight)
    total = sum(len(e.text) for lst in result.excerpts.values() for e in lst)
    assert 0 < total <= 3000 + 600  # one window may overshoot a little, never the whole file


@pytest.mark.parametrize("bad", [CodeSourceError("repo missing")])
async def test_gather_lets_a_repo_level_error_through(bad: Exception) -> None:
    class Broken(FakeSource):
        async def list_files(self, repo: str, ref: str) -> tuple[list[str], bool]:
            raise bad

    with pytest.raises(CodeSourceError, match="repo missing"):
        await gather(Broken({"r": {}}), ["r"], {"company": 5}, "AI-1", SETTINGS)


async def test_a_path_match_without_a_line_match_shows_the_top_of_the_file() -> None:
    source = FakeSource({"r": {"pkg/company_resolution.py": "x = 1\ny = 2\n"}})
    result = await gather(source, ["r"], {"company": 5, "resolution": 5}, "AI-1", SETTINGS)
    [excerpt] = result.excerpts[("r", "pkg/company_resolution.py")]
    assert excerpt.start == 1 and "x = 1" in excerpt.text
