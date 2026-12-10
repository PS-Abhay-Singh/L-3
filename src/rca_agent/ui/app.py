"""Streamlit UI. Run: streamlit run src/rca_agent/ui/app.py (API must be running)."""

from __future__ import annotations

import os
from typing import Any
from urllib.parse import quote

import httpx
import streamlit as st

from rca_agent.agent.rca_markdown import neutralise
from rca_agent.ui.helpers import (
    PROVIDER_NAMES,
    RCA_TIMEOUT_SECONDS,
    UI_TIMEOUT_SECONDS,
    WINDOW_HINT,
    branch_options,
    branch_status_lines,
    build_brief_request,
    build_chat_request,
    build_confirmed_culprit,
    build_rca_request,
    build_trace_request,
    citation_label,
    collect_evidence,
    consent_text,
    filter_tickets,
    llm_caption,
    next_step_hint,
    parse_window_text,
    progress_steps,
    shorten,
    show_llm_caption,
    status_badge,
    ticket_label,
)

API_URL = os.environ.get("RCA_API_URL", "http://localhost:8000")

CHECKLIST_MODE = "Checklist evidence"
TRACE_MODE = "Langfuse traces + context"
# Everything trace mode keeps in st.session_state; cleared when another ticket is picked.
TRACE_STATE = (
    "trace_key",
    "trace_analysis",
    "trace_context",
    "trace_suspects",
    "trace_ready",
    "analysis_source",
    "trace_turns",
    "confirmed_culprit",
    "rca_report",
)

STATUS_LABELS = {
    "ok": "✅ OK",
    "needs_more": "⚠️ Needs more",
    "missing": "❌ Missing",
    "skipped": "⏭️ Skipped",
}
CONFIDENCE_LABELS = {"high": "🟢 high", "medium": "🟡 medium", "low": "⚪ low"}


def api(method: str, path: str, payload: Any = None, timeout: float = UI_TIMEOUT_SECONDS) -> Any:
    resp = httpx.request(method, f"{API_URL}{path}", json=payload, timeout=timeout)
    resp.raise_for_status()
    return resp.json()


def fetch_branches(key: str, branch: str = "") -> dict[str, Any]:
    """The branch list (or, with `branch`, which repos have it). Remembered for this session so a
    page rerun does not ask Bitbucket again; "Reload branches" forgets them."""
    cache: dict[tuple[str, str], dict[str, Any]] = st.session_state.setdefault("branch_cache", {})
    if (key, branch) not in cache:
        query = f"?branch={quote(branch, safe='')}" if branch else ""
        cache[(key, branch)] = api("GET", f"/tickets/{key}/code-branches{query}")
    return cache[(key, branch)]


def render_code_panel(key: str, providers: list[str]) -> None:
    """Sidebar: use the code or not, which branch, who may receive the code, and hints."""
    st.markdown("**Code (working branch)**")
    st.checkbox(
        "Use the code to write the brief",
        value=True,
        key="use_code",
        help="Reads the branch below, so the problem, expected solution and evidence checklist "
        "come from what the code does. Untick for a brief from the ticket text alone.",
    )
    if not st.session_state.get("use_code"):
        st.caption("Ticket-only brief: it will not be checked against the code.")
        return
    try:
        listing = fetch_branches(key)
    except Exception as exc:  # noqa: BLE001
        show_error(exc)
        return
    options = branch_options(listing)
    default = listing.get("default_branch") or ""
    st.selectbox(
        "Code branch",
        options,
        index=options.index(default) if default in options else None,
        accept_new_options=True,
        placeholder="Pick or type a branch (blank = default branch)",
        key="code_branch",
        help="Type to filter, or type a full branch name. Every file is read at that "
        "branch's latest commit, and the RCA reads the same branch.",
    )
    branch = (st.session_state.get("code_branch") or "").strip()
    try:
        for line in branch_status_lines(fetch_branches(key, branch) if branch else listing, branch):
            st.caption(line)
    except Exception as exc:  # noqa: BLE001
        show_error(exc)
    if st.button("Reload branches", use_container_width=True):
        st.session_state.pop("branch_cache", None)
        st.rerun()
    repos = [r["repo"] for r in listing["repos"]]
    st.text_area(
        "Hints (optional: a file, function or log message from the ticket)",
        height=70,
        key=f"brief_hints_{key}",
    )
    st.checkbox(consent_text(repos, providers), key=f"brief_consent_{key}")


def render_brief_basis(brief: dict[str, Any]) -> None:
    """What the brief is based on: the code (branch and commit) or only the ticket text."""
    if brief.get("mode") == "code":
        refs = ", ".join(f"`{ref}`" for ref in brief.get("refs", []))
        st.success(f"Based on the code: {refs}")
        files = brief.get("files_read", [])
        with st.expander(f"Files read ({len(files)})"):
            for f in files:
                st.markdown(f"- `{f['repo']}/{f['path']}` lines {f['start_line']}-{f['end_line']}")
    else:
        st.warning(
            "Not checked against the code: this brief comes from the ticket text only. "
            "Tick 'Use the code' in the sidebar to ground it in the working branch."
        )
    warnings = brief.get("warnings", [])
    if warnings:
        with st.expander(f"Warnings ({len(warnings)})"):
            for warning in warnings:
                st.markdown(f"- {warning}")


def render_evidence_result(result: dict[str, Any]) -> None:
    if result["ready_for_rca"] and result["ai_reviewed"]:
        st.success(
            "Enough usable evidence to go on. Next: find the culprit below (step 6), confirm "
            "it, then generate the RCA from the code."
        )
    elif result["ready_for_rca"]:
        st.success("Rule checks passed, but relevance is not confirmed without the AI review.")
    else:
        st.warning("Not ready for RCA yet. At least one item must be OK. Fix the points below.")
    st.caption(result["summary"])
    for warning in result.get("proceed_warnings", []):
        st.markdown(f"- ⚠️ {warning}")
    if not result["ai_reviewed"]:
        st.warning("The AI review was skipped (rule checks only).")
    show_llm_caption(result.get("llm"))
    show_llm_caption(result.get("vision_llm"), task="images read")
    if result["redactions"]:
        st.caption(f"{result['redactions']} secret(s) were masked before anything was sent to AI.")
    for item in result["items"]:
        st.markdown(f"**{STATUS_LABELS[item['status']]}** · {item['checklist_item']}")
        for p in item["problems"]:
            st.markdown(f"- ❗ {p}")
        for f in item["findings"]:
            st.markdown(f"- {f}")
    if result["follow_up_questions"]:
        st.markdown("**Follow-up questions**")
        for q in result["follow_up_questions"]:
            st.markdown(f"- {q}")


def show_error(exc: Exception) -> None:
    if isinstance(exc, httpx.HTTPStatusError):
        st.error(f"{exc.response.status_code}: {shorten(exc.response.text)}")
    else:
        st.error(f"Cannot reach the API at {API_URL}. Is uvicorn running? ({exc})")


# --- trace mode ---------------------------------------------------------------------------


def render_suspect(index: int, suspect: dict[str, Any]) -> None:
    with st.container(border=True):
        st.markdown(
            f"**{index}. {suspect['stage']}** · confidence "
            f"{CONFIDENCE_LABELS.get(suspect['confidence'], suspect['confidence'])}"
        )
        st.write(suspect["why"])
        if suspect["observation_ids"]:
            st.markdown("Steps: " + ", ".join(f"`{i}`" for i in suspect["observation_ids"]))
        for fact in suspect["evidence"]:
            st.markdown(f"- 🔎 {fact}")
        if suspect["check_next"]:
            st.markdown("**Look next**")
            for step in suspect["check_next"]:
                st.markdown(f"- {step}")


def render_trace_analysis(analysis: dict[str, Any], source: str = "traces") -> None:
    show_llm_caption(analysis.get("llm"))
    for warning in analysis["warnings"]:
        st.warning(warning)
    if analysis["redactions"]:
        st.caption(
            f"{analysis['redactions']} secret(s) were masked before anything was sent to AI."
        )
    if analysis["traces"]:
        st.markdown("**Traces read**")
        for t in analysis["traces"]:
            latency = f"{t['total_latency_s']:.1f}s" if t["total_latency_s"] is not None else "?"
            st.markdown(
                f"- `{t['file']}` · session {t['session_id'] or '?'} · {t['steps']} steps · "
                f"{latency} · ended: {t['outcome'] or '?'}"
            )
    st.markdown(
        "**What the evidence suggests**" if source == "evidence" else "**What the traces suggest**"
    )
    st.write(analysis["summary"])
    suspects = st.session_state.get("trace_suspects") or []
    if suspects:
        st.markdown("**Where to look (most likely first)**")
        for i, suspect in enumerate(suspects, start=1):
            render_suspect(i, suspect)
    else:
        st.info("No suspect stage could be named from these traces.")
    if analysis["missing_info"]:
        st.markdown("**Still unknown**")
        for item in analysis["missing_info"]:
            st.markdown(f"- {item}")
    if st.session_state.get("trace_ready"):
        st.success("Ready for Phase 3: confirm the culprit below, then the code can be compared.")
    else:
        st.warning(
            "Not ready for Phase 3 yet. Check the 'Look next' steps in Langfuse, "
            "then add what you find in the chat below."
        )


def render_chat(key: str) -> None:
    st.subheader("Confirm the culprit")
    st.caption(
        "Talk it through before moving on: correct the AI, add what you saw in Langfuse, or ask "
        "why. The suspects above update after each answer."
    )
    for turn in st.session_state.get("trace_turns", []):
        with st.chat_message(turn["role"]):
            st.write(turn["content"])
            for question in turn.get("questions", []):
                st.markdown(f"- ❓ {question}")
            for warning in turn.get("warnings", []):
                st.caption(f"⚠️ {warning}")
            show_llm_caption(turn.get("llm"))

    message = st.chat_input(
        "e.g. the company id was wrong, not the planner", key=f"trace_chat_{key}"
    )
    if not message:
        return
    analysis = st.session_state["trace_analysis"]
    try:
        body = build_chat_request(
            digest=analysis["digest"],
            summary=analysis["summary"],
            suspects=st.session_state.get("trace_suspects", []),
            context=st.session_state.get("trace_context", ""),
            turns=st.session_state.get("trace_turns", []),
            message=message,
            source=st.session_state.get("analysis_source", "traces"),
        )
    except ValueError as exc:
        st.error(str(exc))
        return
    with st.spinner("Thinking..."):
        try:
            reply = api("POST", f"/tickets/{key}/trace-chat", body)
        except Exception as exc:  # noqa: BLE001
            show_error(exc)
            return
    turns = st.session_state.get("trace_turns", [])
    st.session_state["trace_turns"] = [
        *turns,
        {"role": "user", "content": body["message"]},
        {
            "role": "assistant",
            "content": reply["reply"],
            "questions": reply["questions"],
            "warnings": reply["warnings"],
            "llm": reply.get("llm"),
        },
    ]
    st.session_state["trace_suspects"] = reply["suspects"]
    st.session_state["trace_ready"] = reply["ready_for_phase3"]
    st.rerun()


SOURCE_LABELS = {"bitbucket": "Bitbucket, read-only", "sample": "sample repos (dev mode)"}


def render_rca_report(report: dict[str, Any]) -> None:
    st.subheader("Root cause analysis")
    n = neutralise  # AI text must not load images or HTML from the page
    summary_row = st.columns(4)
    summary_row[0].metric("Confidence", str(report["confidence"]).title())
    summary_row[1].metric("Hypotheses", len(report["hypotheses"]))
    summary_row[2].metric("Code ranges read", len(report["files_read"]))
    summary_row[3].metric("AI calls", len(report["llm"]))
    shown: set[tuple[str, str]] = set()
    for info in report["llm"]:
        caption = llm_caption(info)
        if caption and caption not in shown:
            shown.add(caption)
            (st.warning if caption[0] == "warning" else st.info)(caption[1])
    for warning in report["warnings"]:
        st.warning(n(warning))
    level = CONFIDENCE_LABELS.get(report["confidence"], report["confidence"])
    st.markdown(f"**Confidence: {level}**")
    st.write(n(report["summary"]))
    st.markdown("**Root cause**")
    st.write(n(report["root_cause"]))
    for number, hypothesis in enumerate(report["hypotheses"], start=1):
        with st.container(border=True):
            level = CONFIDENCE_LABELS.get(hypothesis["confidence"], hypothesis["confidence"])
            st.markdown(f"**{number}. {n(hypothesis['title'])}** · {level}")
            st.write(n(hypothesis["explanation"]))
            for fact in hypothesis["trace_evidence"]:
                st.markdown(f"- 🔎 {n(fact)}")
            for c in hypothesis["code"]:
                st.markdown(
                    f"- 📄 `{c['repo']}/{c['path']}` lines {c['start_line']}-{c['end_line']}"
                )
                if c["quote"].strip():
                    st.code(c["quote"].strip(), language=None)
            if hypothesis["commits"]:
                st.markdown("Commits: " + ", ".join(f"`{c}`" for c in hypothesis["commits"]))
    st.markdown("**Suggested fix**")
    st.write(n(report["suggested_fix"]))
    for title, items in (
        ("Not proven", report["not_proven"]),
        ("Check next", report["next_checks"]),
        ("Related pull requests", report["related_pull_requests"]),
    ):
        if items:
            st.markdown(f"**{title}**")
            for item in items:
                st.markdown(f"- {n(item)}")
    if report["files_read"]:
        with st.expander(f"Code read ({len(report['files_read'])} file ranges)"):
            for f in report["files_read"]:
                st.markdown(
                    f"- `{f['repo']}/{f['path']}` lines {f['start_line']}-{f['end_line']} "
                    f"({f['ref']})"
                )
    if report["refs"]:
        st.caption(
            "Read from: " + ", ".join(report["refs"]) + ". The code may differ from the version "
            "that ran when the trace was recorded."
        )
    if report["redactions"]:
        st.caption(f"{report['redactions']} secret(s) were masked before anything was sent to AI.")
    with st.expander("Markdown (copy into the Jira ticket)"):
        st.code(report["markdown"], language="markdown")


def render_rca(key: str) -> None:
    st.subheader("Root cause analysis")
    try:
        repos = api("GET", f"/tickets/{key}/code-repos")
    except Exception as exc:  # noqa: BLE001
        show_error(exc)
        return
    if not repos["repos"]:
        st.warning(
            "No repositories are mapped to this ticket's project. Set PROJECT_REPO_MAP in .env, "
            'for example {"PAY": ["your-repo"]}, then restart the API.'
        )
        return
    st.markdown(
        "Repositories to read: "
        + ", ".join(f"`{r}`" for r in repos["repos"])
        + f" ({SOURCE_LABELS.get(repos['source'], repos['source'])})"
    )
    st.text_area(
        "Hints (optional: a file, function or module to look at)",
        height=80,
        key=f"rca_hints_{key}",
    )
    st.checkbox(consent_text(repos["repos"], repos["providers"]), key=f"rca_consent_{key}")
    if st.button("Generate RCA", type="primary"):
        try:
            body = build_rca_request(st.session_state, key)
        except ValueError as exc:
            st.error(str(exc))
        else:
            with st.spinner("Reading the code and working out the root cause..."):
                try:
                    st.session_state["rca_report"] = api(
                        "POST", f"/tickets/{key}/rca", body, timeout=RCA_TIMEOUT_SECONDS
                    )
                    st.toast("RCA ready: scroll down to read it.", icon="✅")
                except Exception as exc:  # noqa: BLE001
                    show_error(exc)
    report = st.session_state.get("rca_report")
    if report:
        render_rca_report(report)


def render_confirm(key: str) -> None:
    suspects = st.session_state.get("trace_suspects") or []
    if suspects:
        labels = [f"{i}. {s['stage']} ({s['confidence']})" for i, s in enumerate(suspects, 1)]
        choice = st.radio("Which stage is the culprit?", labels, key=f"culprit_choice_{key}")
        chosen = suspects[labels.index(choice)] if choice in labels else suspects[0]
        if chosen["confidence"] == "low":
            st.caption("The AI has low confidence in this stage. Confirm only if you are sure.")
        if st.button("Confirm culprit", type="primary"):
            st.session_state["confirmed_culprit"] = build_confirmed_culprit(
                chosen,
                st.session_state["trace_analysis"]["traces"],
                st.session_state.get("trace_turns", []),
            )
            st.session_state.pop("rca_report", None)  # it was about the previous culprit
            st.toast(f"Culprit confirmed: {chosen['stage']}", icon="📌")
    confirmed = st.session_state.get("confirmed_culprit")
    if confirmed:
        st.success(
            f"Culprit confirmed: {confirmed['stage']}. The RCA compares the repository code with "
            "the ticket and the trace, starting from this."
        )
        with st.expander("What the RCA starts from"):
            st.json(confirmed)
        render_rca(key)


def render_culprit_flow(key: str, source: str) -> None:
    """The analysis, the chat, Confirm culprit and Generate RCA, in the tab that produced them."""
    analysis = st.session_state.get("trace_analysis")
    if not analysis or st.session_state.get("analysis_source", "traces") != source:
        return
    st.subheader("Evidence analysis" if source == "evidence" else "Trace analysis")
    render_trace_analysis(analysis, source)
    render_chat(key)
    render_confirm(key)


def render_trace_mode(key: str) -> None:
    with st.container(border=True):
        st.subheader("Langfuse traces")
        st.caption(
            "Upload one or more trace exports (JSON) and say what the ticket is about. One trace "
            "is enough. The AI names the stage most likely behind the problem."
        )
        st.caption(
            "Secrets in the traces and your context are masked before anything is sent to AI."
        )
        st.file_uploader(
            "Langfuse trace exports",
            type=["json"],
            accept_multiple_files=True,
            key=f"trace_files_{key}",
        )
        st.text_area(
            "Context (what is wrong, session or stage ids, what you already checked)",
            height=120,
            key=f"trace_ctx_{key}",
        )
        if st.button("Analyze traces", type="primary"):
            try:
                request = build_trace_request(st.session_state, key)
            except ValueError as exc:
                st.error(str(exc))
            else:
                with st.spinner("Reading the traces..."):
                    try:
                        analysis = api("POST", f"/tickets/{key}/trace-analysis", request)
                    except Exception as exc:  # noqa: BLE001
                        show_error(exc)
                    else:
                        st.session_state["trace_key"] = key
                        st.session_state["analysis_source"] = "traces"
                        st.session_state["trace_analysis"] = analysis
                        st.session_state["trace_context"] = request["context"]
                        st.session_state["trace_suspects"] = analysis["suspects"]
                        st.session_state["trace_ready"] = analysis["ready_for_phase3"]
                        st.session_state["trace_turns"] = []
                        st.session_state.pop("confirmed_culprit", None)
                        st.session_state.pop("rca_report", None)
                        st.toast("Traces analyzed", icon="🔎")

    render_culprit_flow(key, "traces")


# --- checklist mode -----------------------------------------------------------------------


def render_evidence_culprit(key: str, brief: dict[str, Any]) -> None:
    """Step 6: find the culprit from the evidence just checked, then the same flow as traces."""
    st.subheader("6. Find the culprit")
    st.caption(
        "The AI reads the text of your evidence (pasted text and text files, not screenshots) and "
        "names the stage most likely behind the problem. Talk it through, confirm the culprit, "
        "then generate the RCA from the code."
    )
    st.text_area(
        "What do you already know? (optional)",
        height=80,
        key=f"evid_ctx_{key}",
    )
    if st.button("Find culprit from evidence", type="primary"):
        try:
            evidence = collect_evidence(st.session_state, key, brief)
        except ValueError as exc:
            st.error(str(exc))
        else:
            if not evidence or all(e["skipped"] for e in evidence):
                st.error("Add evidence for at least one checklist item first.")
            else:
                context = (st.session_state.get(f"evid_ctx_{key}") or "").strip()
                with st.spinner("Reading the evidence..."):
                    try:
                        analysis = api(
                            "POST",
                            f"/tickets/{key}/evidence/culprit",
                            {"evidence": evidence, "context": context},
                        )
                    except Exception as exc:  # noqa: BLE001
                        show_error(exc)
                    else:
                        st.session_state["trace_key"] = key
                        st.session_state["analysis_source"] = "evidence"
                        st.session_state["trace_analysis"] = analysis
                        st.session_state["trace_context"] = context
                        st.session_state["trace_suspects"] = analysis["suspects"]
                        st.session_state["trace_ready"] = analysis["ready_for_phase3"]
                        st.session_state["trace_turns"] = []
                        st.session_state.pop("confirmed_culprit", None)
                        st.session_state.pop("rca_report", None)
                        st.toast("Evidence analyzed", icon="🔎")
    render_culprit_flow(key, "evidence")


def render_checklist_mode(key: str) -> None:
    brief = st.session_state.get("brief")
    if not brief:
        st.info("Pick a ticket and click **Analyze ticket**.")
        return
    show_llm_caption(brief.get("llm"))
    render_brief_basis(brief)
    with st.container(border=True):
        st.subheader("1. The problem, in simple words")
        st.write(brief["problem"])
        st.subheader("2. Expected solution")
        st.write(brief["expected_solution"])
        if brief.get("code_facts"):
            st.markdown("**What the code does**")
            for fact in brief["code_facts"]:
                where = ", ".join(f"`{citation_label(c)}`" for c in fact["code"])
                st.markdown(f"- {fact['statement']} ({where})")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Known from the ticket**")
            for f in brief["known_facts"]:
                st.markdown(f"- {f}")
        with c2:
            st.markdown("**Not in the ticket (unknowns)**")
            for u in brief["unknowns"]:
                st.markdown(f"- {u}")
        st.subheader("3. Evidence needed for RCA")
        refs_by_item = {r["item"]: r for r in brief.get("evidence_refs", [])}
        for i, e in enumerate(brief["evidence_needed"], start=1):
            with st.expander(f"{i}. {e['item']}", expanded=(i == 1)):
                st.caption(e["why"])
                for n, step in enumerate(e["steps"], start=1):
                    st.markdown(f"{n}. {step}")
                found = refs_by_item.get(e["item"], {})
                if found.get("search_for"):
                    st.markdown("**Search for (taken from the code):**")
                    for term in found["search_for"]:
                        st.code(term, language=None)
                if found.get("code"):
                    st.caption(
                        "Produced at: " + ", ".join(citation_label(c) for c in found["code"])
                    )

    with st.container(border=True):
        st.subheader("4. Add your evidence")
        st.caption(
            "Paste or upload what you collected for each item above, then check it. "
            "You can upload several files per item, including PNG/JPG screenshots. "
            "One good item is enough to go on."
        )
        st.caption(
            "Screenshots are read by an AI model and cannot be masked, so crop out passwords, "
            "keys and personal data first. Text you paste or upload has secrets masked."
        )
        for i, e in enumerate(brief["evidence_needed"]):
            with st.expander(f"{i + 1}. {e['item']}", expanded=(i == 0)):
                skipped = st.checkbox("I can't get this", key=f"skip_{key}_{i}")
                if skipped:
                    st.text_input("Why not?", key=f"skip_reason_{key}_{i}")
                else:
                    st.text_area("Paste here", height=140, key=f"text_{key}_{i}")
                    st.file_uploader(
                        "...or upload files",
                        type=["log", "txt", "json", "csv", "png", "jpg", "jpeg"],
                        accept_multiple_files=True,
                        key=f"file_{key}_{i}",
                    )
        w1, w2 = st.columns(2)
        w1.text_input(f"Incident window start (UTC, {WINDOW_HINT})", key=f"win_start_{key}")
        w2.text_input(f"Incident window end (UTC, {WINDOW_HINT})", key=f"win_end_{key}")
        st.text_input("Example failing request or trace id", key=f"example_id_{key}")

        if st.button("Check evidence", type="primary"):
            try:
                window_start = parse_window_text(st.session_state.get(f"win_start_{key}", ""))
                window_end = parse_window_text(st.session_state.get(f"win_end_{key}", ""))
                evidence = collect_evidence(st.session_state, key, brief)
            except ValueError as exc:
                st.error(str(exc))
            else:
                payload = {
                    "brief": brief,
                    "evidence": evidence,
                    "window_start": window_start,
                    "window_end": window_end,
                    "example_id": (st.session_state.get(f"example_id_{key}") or "").strip() or None,
                }
                with st.spinner("Checking the evidence..."):
                    try:
                        st.session_state["evidence_result"] = api(
                            "POST", f"/tickets/{key}/evidence/check", payload
                        )
                    except Exception as exc:  # noqa: BLE001
                        show_error(exc)

    result = st.session_state.get("evidence_result")
    if result:
        with st.container(border=True):
            st.subheader("5. Evidence check")
            render_evidence_result(result)
        with st.container(border=True):
            render_evidence_culprit(key, brief)


STRIP_STYLE = (
    "<style>.steps{display:flex;gap:.5rem;flex-wrap:wrap;margin:.25rem 0 .75rem}"
    ".step{padding:.25rem .8rem;border-radius:999px;font-size:.9rem;"
    "border:1px solid rgba(128,128,128,.4)}"
    ".step.done{background:rgba(33,160,80,.15);border-color:rgba(33,160,80,.6)}"
    ".step.current{background:rgba(30,110,230,.15);border-color:rgba(30,110,230,.7);"
    "font-weight:600}"
    ".step.todo{opacity:.6}</style>"
)
STEP_ICONS = {"done": "✓", "current": "▶", "todo": "○"}


def render_progress_strip(steps: list[tuple[str, str]]) -> None:
    """Where the engineer is in the flow: ticket, evidence, culprit, RCA."""
    pills = "".join(
        f'<span class="step {status}">{STEP_ICONS[status]} {i}. {label}</span>'
        for i, (label, status) in enumerate(steps, start=1)
    )
    st.markdown(f'{STRIP_STYLE}<div class="steps">{pills}</div>', unsafe_allow_html=True)


# --- page ---------------------------------------------------------------------------------

st.set_page_config(page_title="Ticket RCA Agent", page_icon="🔎", layout="wide")
st.title("Ticket RCA Agent")

try:
    health = api("GET", "/health")
    tickets = api("GET", "/tickets")
except Exception as exc:  # noqa: BLE001
    show_error(exc)
    st.stop()

try:
    in_progress: list[dict[str, Any]] | None = api("GET", "/tickets/in-progress")
except Exception:  # noqa: BLE001  # an older API has no such route; the To Do list still works
    in_progress = None

LIST_TODO, LIST_PROGRESS = "todo", "in_progress"

with st.sidebar:
    mode = "DEV (sample tickets)" if health["dev_mode"] else "Jira (read-only)"
    st.caption(f"Mode: **{mode}**")
    # Older API versions only send openai_configured, so fall back to that.
    providers = health.get("providers", ["openai"] if health["openai_configured"] else [])
    if providers:
        names = [PROVIDER_NAMES.get(p, p) for p in providers]
        st.caption(
            "AI providers: "
            + ", then ".join(n if i == 0 else f"{n} fallback" for i, n in enumerate(names))
        )
    else:
        st.warning("No AI key (OPENAI_API_KEY or NVIDIA_API_KEY): only canned briefs will work.")
    if not tickets and not in_progress:
        st.info("No To Do tickets found.")
        st.stop()

    st.markdown("**Tickets**")
    lists = {LIST_TODO: ("To Do", tickets)}
    if in_progress is not None:
        lists[LIST_PROGRESS] = ("In Progress, mine", in_progress)
    else:
        st.caption("The In Progress list needs the newer API: restart the API to enable it.")
    which = st.radio(
        "Ticket list",
        list(lists),
        format_func=lambda name: f"{lists[name][0]} ({len(lists[name][1])})",
        key="ticket_list",
        horizontal=True,
        label_visibility="collapsed",
    )
    list_title, list_tickets = lists[which]
    if not list_tickets:
        st.info(f"No {list_title.split(',')[0]} tickets found.")
        st.stop()
    st.text_input("Search tickets", key="ticket_filter", placeholder="key, title or project")
    matching = filter_tickets(list_tickets, st.session_state.get("ticket_filter", ""))
    if not matching:
        st.info("No tickets match the search.")
        st.stop()
    labels = {ticket_label(t): t["key"] for t in matching}
    choice = st.selectbox("Ticket", list(labels), key=f"ticket_pick_{which}")
    key = labels[choice]
    analyze = st.button("Analyze ticket", type="primary", use_container_width=True)
    if st.button(
        "Refresh from Jira",
        use_container_width=True,
        help="Jira answers are remembered for a few minutes. Click to fetch them again now.",
    ):
        try:
            api("POST", "/cache/clear")
        except Exception as exc:  # noqa: BLE001
            show_error(exc)
        else:
            st.toast("Refreshed: the next load asks Jira again", icon="🔄")
            st.rerun()
    if health.get("code_source"):  # an older API has no code branches: no panel
        render_code_panel(key, providers)

if st.session_state.get("brief_key") != key:
    st.session_state.pop("brief", None)
    st.session_state.pop("evidence_result", None)

if st.session_state.get("trace_key") not in (None, key):
    for name in TRACE_STATE:
        st.session_state.pop(name, None)

if analyze:
    try:
        brief_body = build_brief_request(st.session_state, key)
    except ValueError as exc:
        st.error(str(exc))
    else:
        with st.spinner(
            "Reading the code and preparing the brief..."
            if brief_body
            else "Reading the ticket and preparing the brief..."
        ):
            try:
                st.session_state["brief"] = api(
                    "POST",
                    f"/tickets/{key}/brief",
                    brief_body,
                    timeout=RCA_TIMEOUT_SECONDS if brief_body else UI_TIMEOUT_SECONDS,
                )
                st.session_state["brief_key"] = key
            except Exception as exc:  # noqa: BLE001
                show_error(exc)

try:
    ticket = api("GET", f"/tickets/{key}")
except Exception as exc:  # noqa: BLE001
    show_error(exc)
    st.stop()

steps = progress_steps(st.session_state, key)
render_progress_strip(steps)
st.info(next_step_hint(steps))

# The ticket on top, the work below it, both at full width (no cramped half-width columns).
with st.container(border=True):
    st.subheader(f"{ticket['key']}: {ticket['title']}")
    st.markdown(f"{status_badge(ticket['status'])} :gray-badge[{ticket['project']}]")
    description_col, comments_col = st.columns(2)
    with description_col, st.expander("Ticket description", expanded=False):
        st.text(ticket["description"] or "(empty)")
    with comments_col, st.expander(f"Comments ({len(ticket['comments'])})", expanded=False):
        for c in ticket["comments"]:
            st.markdown(f"**{c['author']}** · {c['created']}")
            st.text(c["body"])

st.markdown("##### How do you want to find the culprit?")
# Both tabs are drawn on every run, so what you typed in one is kept while you use the other.
checklist_tab, trace_tab = st.tabs([CHECKLIST_MODE, TRACE_MODE])
with checklist_tab:
    render_checklist_mode(key)
with trace_tab:
    render_trace_mode(key)
