"""Render an RCAReport as Markdown the engineer can paste into the Jira ticket."""

from __future__ import annotations

from rca_agent.models import RCAReport


def neutralise(text: str) -> str:
    """Make AI-written text inert: no image that loads from a stranger's server, no HTML."""
    return text.replace("![", "!\\[").replace("<", "&lt;")


def render_markdown(report: RCAReport) -> str:
    n = neutralise
    out: list[str] = ["# Root cause analysis", "", n(report.summary), ""]
    out += ["## Root cause", "", f"**Confidence: {report.confidence}.** {n(report.root_cause)}", ""]
    if report.hypotheses:
        out += ["## Hypotheses", ""]
        for number, hypothesis in enumerate(report.hypotheses, start=1):
            out += [
                f"### {number}. {n(hypothesis.title)} ({hypothesis.confidence})",
                "",
                n(hypothesis.explanation),
                "",
            ]
            if hypothesis.trace_evidence:
                out += [
                    "Trace evidence:",
                    *[f"- {n(fact)}" for fact in hypothesis.trace_evidence],
                    "",
                ]
            if hypothesis.code:
                out.append("Code:")
                for c in hypothesis.code:
                    out.append(f"- `{c.repo}/{c.path}:{c.start_line}-{c.end_line}`")
                    if c.quote.strip():
                        out.append(f"  > {n(c.quote.strip())}")
                out.append("")
            if hypothesis.commits:
                out += [f"Commits: {', '.join(hypothesis.commits)}", ""]
    out += ["## Suggested fix", "", n(report.suggested_fix), ""]
    out += _bullets("Not proven", report.not_proven)
    out += _bullets("Check next", report.next_checks)
    out += _bullets("Related pull requests", report.related_pull_requests)
    if report.files_read:
        out += ["## Code read", ""]
        out += [
            f"- `{f.repo}/{f.path}` lines {f.start_line}-{f.end_line} ({f.ref})"
            for f in report.files_read
        ]
        out.append("")
    if report.refs:
        out += [
            f"Read from: {', '.join(report.refs)}. The code may differ from the version that ran "
            "when the trace was recorded.",
            "",
        ]
    out += _bullets("Warnings", report.warnings)
    return "\n".join(out).rstrip() + "\n"


def _bullets(title: str, items: list[str]) -> list[str]:
    if not items:
        return []
    return [f"## {title}", "", *[f"- {neutralise(item)}" for item in items], ""]
