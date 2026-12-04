from __future__ import annotations

from rca_agent.agent.rca_checks import check_report
from rca_agent.agent.rca_retrieval import Retrieval
from rca_agent.integrations.code_source import CommitInfo
from rca_agent.models import LLMRCA, CodeCitation, Hypothesis

CODE = "\n".join(
    [
        "def candidate_ids(matches):",
        "    # one id per matching company name",
        "    return [str(m['parent_id']) for m in matches]",
        "",
        "def other():",
        "    return 1",
    ]
)
TRACE = "entity_resolution_candidate_ids: [10417, 10417, 10417]\nQuestion: Acme store sales"


def retrieval(sent: list[tuple[int, int]] | None = None) -> Retrieval:
    r = Retrieval()
    r.store.add("repo", "pkg/a.py", "main", CODE)
    r.sent[("repo", "pkg/a.py")] = sent if sent is not None else [(1, 3)]
    r.commits[("repo", "pkg/a.py")] = [CommitInfo("abcdef1234567890", "2026-11-30", "dev", "fix")]
    return r


def cite(
    start: int = 3, end: int = 3, quote: str = "m['parent_id']", path: str = "pkg/a.py"
) -> CodeCitation:
    return CodeCitation(repo="repo", path=path, start_line=start, end_line=end, quote=quote)


def hypothesis(
    *,
    confidence: str = "high",
    code: list[CodeCitation] | None = None,
    trace: list[str] | None = None,
    commits: list[str] | None = None,
    title: str = "ids collapse",
) -> Hypothesis:
    return Hypothesis(
        title=title,
        explanation="e",
        confidence=confidence,  # type: ignore[arg-type]
        trace_evidence=trace if trace is not None else ["entity_resolution_candidate_ids"],
        code=code if code is not None else [cite()],
        commits=commits or [],
    )


def report(*hyps: Hypothesis) -> LLMRCA:
    return LLMRCA(
        summary="s",
        root_cause="r",
        hypotheses=list(hyps),
        suggested_fix="f",
        not_proven=[],
        next_checks=[],
    )


def run(*hyps: Hypothesis, sent: list[tuple[int, int]] | None = None) -> tuple:  # type: ignore[type-arg]
    return check_report(report(*hyps), retrieval(sent), TRACE)


def test_a_fully_backed_hypothesis_keeps_high_confidence() -> None:
    hyps, warnings, confidence = run(hypothesis())
    assert confidence == "high" and hyps[0].code == [cite()] and warnings == []
    assert hyps[0].trace_evidence == ["entity_resolution_candidate_ids"]


def test_citation_to_a_file_that_was_not_fetched_is_dropped() -> None:
    hyps, warnings, confidence = run(hypothesis(code=[cite(path="pkg/ghost.py")]))
    assert hyps[0].code == [] and confidence == "low"
    assert any("not read" in w or "not fetched" in w for w in warnings)


def test_citation_outside_the_file_or_inverted_is_dropped() -> None:
    for start, end in [(1, 99), (0, 2), (4, 2)]:
        hyps, _, _ = run(hypothesis(code=[cite(start, end, quote="")]))
        assert hyps[0].code == [], (start, end)


def test_citation_must_be_inside_the_lines_the_ai_was_shown() -> None:
    # the file has 6 lines but only lines 1-3 were ever sent
    hyps, warnings, confidence = run(hypothesis(code=[cite(5, 6, quote="")]), sent=[(1, 3)])
    assert hyps[0].code == [] and confidence == "low"
    assert any("shown" in w for w in warnings)


def test_a_quote_that_is_not_in_the_cited_lines_is_dropped() -> None:
    hyps, _, _ = run(hypothesis(code=[cite(3, 3, quote="return secret_backdoor()")]))
    assert hyps[0].code == []


def test_quote_matching_ignores_case_and_spacing() -> None:
    hyps, _, _ = run(hypothesis(code=[cite(3, 3, quote="STR(M['parent_id'])   FOR m")]))
    assert len(hyps[0].code) == 1


def test_an_empty_quote_is_allowed_for_a_valid_range() -> None:
    hyps, _, _ = run(hypothesis(code=[cite(1, 3, quote="")]))
    assert len(hyps[0].code) == 1


def test_invented_commits_are_dropped_and_prefixes_resolve() -> None:
    hyps, warnings, _ = run(hypothesis(commits=["abcdef1", "0000000000", "zz"]))
    assert hyps[0].commits == ["abcdef1234"]  # the prefix resolved to the fetched commit
    assert any("commit" in w for w in warnings)


def test_trace_evidence_must_come_from_the_trace() -> None:
    hyps, warnings, confidence = run(
        hypothesis(trace=["entity_resolution_candidate_ids", "the planner chose the wrong tool"])
    )
    assert hyps[0].trace_evidence == ["entity_resolution_candidate_ids"]
    assert confidence == "high" and any("trace" in w for w in warnings)


def test_confidence_caps() -> None:
    # no valid code -> low, even if the model said high
    assert run(hypothesis(code=[]))[2] == "low"
    # code but no grounded trace fact -> at most medium
    assert run(hypothesis(trace=["not in the trace at all"]))[2] == "medium"
    # the model's own lower confidence is never raised
    assert run(hypothesis(confidence="low"))[2] == "low"
    assert run(hypothesis(confidence="medium"))[2] == "medium"
    # nothing at all -> low
    assert run()[2] == "low"


def test_at_most_three_hypotheses_and_overall_confidence_is_the_top_ones() -> None:
    hyps, warnings, confidence = run(
        hypothesis(confidence="medium", title="a"),
        hypothesis(title="b"),
        hypothesis(title="c"),
        hypothesis(title="d"),
    )
    assert [h.title for h in hyps] == ["a", "b", "c"] and confidence == "medium"
    assert any("3" in w for w in warnings)


def test_a_quote_of_masked_text_still_matches() -> None:
    r = Retrieval()
    r.store.add("repo", "pkg/c.py", "main", 'key = "sk-ABCDEFGHIJKLMNOPQRSTUVWXYZ0123"\nx = 1\n')
    r.sent[("repo", "pkg/c.py")] = [(1, 2)]
    cited = CodeCitation(
        repo="repo", path="pkg/c.py", start_line=1, end_line=1, quote='key = "[REDACTED]"'
    )
    hyps, _, _ = check_report(report(hypothesis(code=[cited])), r, TRACE)
    assert len(hyps[0].code) == 1
