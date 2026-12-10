"""The brief's claims about code survive only if the cited lines were really read."""

from __future__ import annotations

from rca_agent.agent.brief_checks import NOT_CHECKED, check_brief
from rca_agent.agent.rca_retrieval import Excerpt, Retrieval
from rca_agent.models import CodeCitation, CodeFact, LLMCodeBrief, LLMEvidenceItem

CODE = (
    "def resolve_company(matches):\n"
    "    log.info('company resolved: %s', matches)\n"
    "    return [m['parent_id'] for m in matches]\n"
)


def retrieval(shown: tuple[int, int] = (1, 3)) -> Retrieval:
    result = Retrieval()
    result.store.add("repo", "gates/company.py", "backup/prod", CODE)
    lines = CODE.splitlines()
    start, end = shown
    result.add_excerpt(
        "repo", "gates/company.py", Excerpt(start, end, "\n".join(lines[start - 1 : end]))
    )
    return result


def cite(start: int = 2, end: int = 2, quote: str = "company resolved") -> CodeCitation:
    return CodeCitation(
        repo="repo", path="gates/company.py", start_line=start, end_line=end, quote=quote
    )


def brief(
    facts: list[CodeFact] | None = None, items: list[LLMEvidenceItem] | None = None
) -> LLMCodeBrief:
    return LLMCodeBrief(
        problem="The agent picks the wrong company.",
        expected_solution="It should ask which company is meant.",
        known_facts=["Per the ticket: two Acme companies exist."],
        code_facts=facts or [],
        unknowns=["Which Acme the user meant."],
        evidence_needed=items or [],
    )


def item(search_for: list[str], code: list[CodeCitation] | None = None) -> LLMEvidenceItem:
    return LLMEvidenceItem(
        item="Logs of the company gate",
        why="Shows what the gate matched.",
        steps=["Open the logs", "Search for the message"],
        search_for=search_for,
        code=code or [],
    )


def test_a_fact_backed_by_a_real_citation_is_kept_and_the_brief_is_grounded() -> None:
    fact = CodeFact(statement="The gate logs every match it resolved.", code=[cite()])
    checked = check_brief(brief([fact]), retrieval())
    assert checked.grounded and checked.warnings == []
    assert checked.code_facts == [fact]
    assert checked.problem == "The agent picks the wrong company."


def test_a_fact_whose_citation_is_invented_is_dropped_and_the_brief_is_marked() -> None:
    wrong_file = CodeCitation(
        repo="repo", path="nope.py", start_line=1, end_line=2, quote="company resolved"
    )
    fact = CodeFact(statement="The gate does X.", code=[wrong_file])
    checked = check_brief(brief([fact]), retrieval())
    assert checked.code_facts == [] and not checked.grounded
    assert checked.problem.startswith(NOT_CHECKED)
    assert checked.expected_solution.startswith(NOT_CHECKED)
    assert any("nope.py" in w for w in checked.warnings)


def test_lines_the_ai_was_not_shown_cannot_be_cited() -> None:
    fact = CodeFact(statement="It logs.", code=[cite(2, 2)])
    checked = check_brief(brief([fact]), retrieval(shown=(1, 1)))
    assert checked.code_facts == []
    assert any("not shown" in w for w in checked.warnings)


def test_a_quote_that_is_not_in_the_cited_lines_drops_the_citation() -> None:
    fact = CodeFact(statement="It logs.", code=[cite(quote="something else entirely")])
    checked = check_brief(brief([fact]), retrieval())
    assert checked.code_facts == [] and any("quote" in w for w in checked.warnings)


def test_a_fact_keeps_only_its_valid_citations() -> None:
    bad = cite(9, 12)
    fact = CodeFact(statement="It returns parent ids.", code=[bad, cite(3, 3, "parent_id")])
    checked = check_brief(brief([fact]), retrieval())
    assert [c.start_line for c in checked.code_facts[0].code] == [3]


def test_search_terms_must_be_in_the_code_that_was_read() -> None:
    real = item(["company resolved", "not in any file at all"], [cite()])
    checked = check_brief(brief([CodeFact(statement="s", code=[cite()])], [real]), retrieval())
    assert checked.evidence_refs[0].search_for == ["company resolved"]
    assert any("search term" in w for w in checked.warnings)
    assert checked.evidence_needed[0].item == "Logs of the company gate"
    assert checked.evidence_refs[0].code == [cite()]


def test_an_evidence_item_without_code_is_kept_as_a_to_do() -> None:
    checked = check_brief(brief([], [item([], [])]), retrieval())
    assert len(checked.evidence_needed) == 1 and checked.evidence_refs[0].code == []


def test_the_number_of_facts_and_items_is_capped() -> None:
    facts = [CodeFact(statement=f"f{i}", code=[cite()]) for i in range(20)]
    items = [item(["company resolved"], [cite()]) for _ in range(20)]
    checked = check_brief(brief(facts, items), retrieval())
    assert len(checked.code_facts) == 8 and len(checked.evidence_needed) == 8
    assert any("kept" in w for w in checked.warnings)
