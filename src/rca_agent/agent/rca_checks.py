"""Keep the RCA honest: check every citation the model made against what was actually read.

A code citation survives only if the file was fetched, the lines are inside what the AI was shown,
and the quote (if any) is really in those lines. Commits must be among the commits fetched. Trace
evidence must be quoted from the trace, ticket or context. Confidence is then capped by what is
left: no valid code means "low"; no grounded trace fact means at most "medium".
"""

from __future__ import annotations

from rca_agent.agent.grounding import quoted_in
from rca_agent.agent.rca_retrieval import Retrieval
from rca_agent.agent.redaction import redact_code
from rca_agent.models import LLMRCA, CodeCitation, Confidence, Hypothesis

MAX_HYPOTHESES = 3
_ORDER: dict[Confidence, int] = {"low": 0, "medium": 1, "high": 2}
_MIN_COMMIT_PREFIX = 7
_MIN_QUOTE = 4
_MIN_TRACE_FACT = 12  # a shorter quote could match almost anything


def check_report(
    ai: LLMRCA, retrieval: Retrieval, trace_text: str
) -> tuple[list[Hypothesis], list[str], Confidence]:
    """Return the checked hypotheses, warnings about what was dropped, and overall confidence."""
    warnings: list[str] = []
    if len(ai.hypotheses) > MAX_HYPOTHESES:
        warnings.append(f"Only the top {MAX_HYPOTHESES} hypotheses are kept.")
    known_commits = [c.sha for items in retrieval.commits.values() for c in items]
    bad_commits = bad_trace = 0
    checked: list[Hypothesis] = []
    for hypothesis in ai.hypotheses[:MAX_HYPOTHESES]:
        code: list[CodeCitation] = []
        for citation in hypothesis.code:
            problem = _citation_problem(citation, retrieval)
            if problem:
                warnings.append(
                    f"Dropped the citation {citation.repo}/{citation.path}:"
                    f"{citation.start_line}-{citation.end_line}: {problem}."
                )
            else:
                code.append(citation)
        commits = []
        for wanted in hypothesis.commits:
            full = _resolve_commit(wanted, known_commits)
            if full:
                commits.append(full[:10])
            else:
                bad_commits += 1
        trace = [
            fact
            for fact in hypothesis.trace_evidence
            if quoted_in(fact, trace_text, min_len=_MIN_TRACE_FACT)
        ]
        bad_trace += len(hypothesis.trace_evidence) - len(trace)
        cap: Confidence = "high" if code and trace else "medium" if code else "low"
        confidence = hypothesis.confidence if _ORDER[hypothesis.confidence] <= _ORDER[cap] else cap
        if confidence != hypothesis.confidence:
            reason = "no code citation survived" if not code else "no fact from the trace was found"
            warnings.append(
                f"Hypothesis '{hypothesis.title}': confidence lowered from "
                f"{hypothesis.confidence} to {confidence} ({reason})."
            )
        checked.append(
            hypothesis.model_copy(
                update={
                    "code": code,
                    "commits": commits,
                    "trace_evidence": trace,
                    "confidence": confidence,
                }
            )
        )
    if bad_commits:
        warnings.append(f"{bad_commits} cited commit(s) were not among the commits read; removed.")
    if bad_trace:
        warnings.append(
            f"{bad_trace} trace evidence item(s) were not found in the trace, ticket or context; "
            "removed."
        )
    return checked, warnings, checked[0].confidence if checked else "low"


def _citation_problem(citation: CodeCitation, retrieval: Retrieval) -> str | None:
    store = retrieval.store
    if store.get(citation.repo, citation.path) is None:
        return "that file was not read"
    start, end = citation.start_line, citation.end_line
    if not 1 <= start <= end <= store.line_count(citation.repo, citation.path):
        return "the line range is outside the file"
    if not any(
        low <= start and end <= high
        for low, high in retrieval.sent.get((citation.repo, citation.path), [])
    ):
        return "those lines were not shown to the AI"
    if citation.quote.strip():
        text = store.slice(citation.repo, citation.path, start, end) or ""
        masked = redact_code(text)[0]  # the AI saw the masked text, so it may quote that
        if not (
            quoted_in(citation.quote, text, min_len=_MIN_QUOTE)
            or quoted_in(citation.quote, masked, min_len=_MIN_QUOTE)
        ):
            return "the quote is not in those lines"
    return None


def _resolve_commit(wanted: str, known: list[str]) -> str | None:
    prefix = wanted.strip().lower()
    if len(prefix) < _MIN_COMMIT_PREFIX:
        return None
    return next((sha for sha in known if sha.lower().startswith(prefix)), None)
