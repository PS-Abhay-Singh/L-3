from __future__ import annotations

from rca_agent.agent.rca_markdown import render_markdown
from rca_agent.models import CodeCitation, FileRead, Hypothesis, RCAReport


def make(**overrides: object) -> RCAReport:
    base: dict[str, object] = {
        "summary": "The agent merged three companies into one id.",
        "root_cause": "candidate_ids reads parent_id instead of the company's own id.",
        "confidence": "medium",
        "hypotheses": [
            Hypothesis(
                title="Ids collapse to the parent id",
                explanation="All three matches share parent 10417.",
                confidence="medium",
                trace_evidence=["entity_resolution_candidate_ids: [10417, 10417, 10417]"],
                code=[
                    CodeCitation(
                        repo="ai-supervisor",
                        path="supervisor/gates/company_resolution.py",
                        start_line=6,
                        end_line=8,
                        quote="m['parent_id']",
                    )
                ],
                commits=["abcdef1234"],
            )
        ],
        "suggested_fix": "Use each match's own id when building the candidate list.",
        "not_proven": ["Whether other gates use the same helper."],
        "next_checks": ["Open gate.company_resolution in Langfuse."],
        "files_read": [
            FileRead(
                repo="ai-supervisor",
                path="supervisor/gates/company_resolution.py",
                ref="main",
                start_line=1,
                end_line=14,
            )
        ],
        "refs": ["ai-supervisor@main@abc1234"],
        "related_pull_requests": ["ai-supervisor: #12 AI-101 fix (OPEN)"],
        "warnings": ["1 cited line range was dropped."],
        "redactions": 0,
        "rounds": 1,
        "llm": [],
        "markdown": "",
    }
    base.update(overrides)
    return RCAReport(**base)  # type: ignore[arg-type]


def test_markdown_has_every_part_of_the_report() -> None:
    text = render_markdown(make())
    for expected in [
        "The agent merged three companies into one id.",
        "candidate_ids reads parent_id",
        "Ids collapse to the parent id",
        "ai-supervisor/supervisor/gates/company_resolution.py:6-8",
        "m['parent_id']",
        "entity_resolution_candidate_ids: [10417, 10417, 10417]",
        "abcdef1234",
        "Use each match's own id",
        "Whether other gates use the same helper.",
        "Open gate.company_resolution in Langfuse.",
        "ai-supervisor@main@abc1234",
        "#12 AI-101 fix",
        "1 cited line range was dropped.",
        "medium",
        "may differ from the version that ran",
    ]:
        assert expected in text, expected


def test_empty_sections_have_no_headings() -> None:
    text = render_markdown(
        make(
            hypotheses=[],
            not_proven=[],
            next_checks=[],
            related_pull_requests=[],
            warnings=[],
            files_read=[],
        )
    )
    for heading in ["Hypotheses", "Not proven", "Check next", "Related pull requests", "Warnings"]:
        assert heading not in text
    assert "Root cause" in text and "Suggested fix" in text
