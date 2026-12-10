"""Keep the code-grounded brief honest: check what it says about the code against what was read.

A code claim survives only if its citation passes the same checks as the RCA's (the file was read,
the lines were shown to the AI, the quote is in those lines). A search term the engineer is told
to look for must really appear in the code that was read. A brief with no verified code claim is
marked, so nobody mistakes the AI's reading of the ticket for what the code does.
"""

from __future__ import annotations

from dataclasses import dataclass

from rca_agent.agent.grounding import quoted_in
from rca_agent.agent.rca_checks import citation_problem
from rca_agent.agent.rca_retrieval import Retrieval
from rca_agent.agent.redaction import redact_code
from rca_agent.models import (
    CodeCitation,
    CodeFact,
    EvidenceNeeded,
    EvidenceRefs,
    LLMCodeBrief,
)

MAX_CODE_FACTS = 8
MAX_EVIDENCE_ITEMS = 8
NOT_CHECKED = "Not checked against the code: "
_MIN_TERM = 4


@dataclass
class CheckedBrief:
    problem: str
    expected_solution: str
    code_facts: list[CodeFact]
    evidence_needed: list[EvidenceNeeded]
    evidence_refs: list[EvidenceRefs]
    warnings: list[str]
    grounded: bool  # at least one claim about the code was verified


def check_brief(ai: LLMCodeBrief, retrieval: Retrieval) -> CheckedBrief:
    warnings: list[str] = []
    shown = _shown_text(retrieval)

    def valid(citations: list[CodeCitation]) -> list[CodeCitation]:
        kept: list[CodeCitation] = []
        for citation in citations:
            problem = citation_problem(citation, retrieval)
            if problem:
                warnings.append(
                    f"Dropped the citation {citation.repo}/{citation.path}:"
                    f"{citation.start_line}-{citation.end_line}: {problem}."
                )
            else:
                kept.append(citation)
        return kept

    if len(ai.code_facts) > MAX_CODE_FACTS:
        warnings.append(f"Only the first {MAX_CODE_FACTS} statements about the code are kept.")
    facts: list[CodeFact] = []
    for fact in ai.code_facts[:MAX_CODE_FACTS]:
        code = valid(fact.code)
        if code:
            facts.append(fact.model_copy(update={"code": code}))
        else:
            warnings.append(
                f"Dropped a statement about the code with no verified citation: "
                f"'{fact.statement[:80]}'."
            )

    if len(ai.evidence_needed) > MAX_EVIDENCE_ITEMS:
        warnings.append(f"Only the first {MAX_EVIDENCE_ITEMS} evidence items are kept.")
    needed: list[EvidenceNeeded] = []
    refs: list[EvidenceRefs] = []
    bad_terms = 0
    for entry in ai.evidence_needed[:MAX_EVIDENCE_ITEMS]:
        terms = [t for t in entry.search_for if quoted_in(t, shown, min_len=_MIN_TERM)]
        bad_terms += len(entry.search_for) - len(terms)
        needed.append(EvidenceNeeded(item=entry.item, why=entry.why, steps=entry.steps))
        refs.append(EvidenceRefs(item=entry.item, search_for=terms, code=valid(entry.code)))
    if bad_terms:
        warnings.append(
            f"{bad_terms} search term(s) were not found in the code that was read; removed."
        )

    grounded = bool(facts)
    problem, solution = ai.problem, ai.expected_solution
    if not grounded:
        problem, solution = NOT_CHECKED + problem, NOT_CHECKED + solution
    return CheckedBrief(problem, solution, facts, needed, refs, warnings, grounded)


def _shown_text(retrieval: Retrieval) -> str:
    """Every line the AI was shown (masked as it saw it, and as the file has it)."""
    parts: list[str] = []
    for (repo, path), ranges in retrieval.sent.items():
        for start, end in ranges:
            text = retrieval.store.slice(repo, path, start, end) or ""
            parts.extend([text, redact_code(text)[0]])
    return "\n".join(parts)
