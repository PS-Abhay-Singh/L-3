"""Small pure helpers for the Streamlit UI (kept out of app.py so they can be unit-tested)."""

from __future__ import annotations

import base64
from datetime import datetime
from typing import Any, Protocol

import streamlit as st

from rca_agent.models import (
    IMAGE_SIGNATURES,
    MAX_CHAT_HISTORY,
    MAX_EVIDENCE_CONTENT_CHARS,
    MAX_IMAGE_BYTES,
    MAX_IMAGES_PER_REQUEST,
    MAX_TRACE_FILE_CHARS,
    MAX_TRACE_FILES,
)

WINDOW_FORMAT = "%Y-%m-%d %H:%M"
WINDOW_HINT = "YYYY-MM-DD HH:MM"
# How long the UI waits for the API. Must cover reading images and the review, each of which may
# fail slowly on OpenAI before NVIDIA answers.
UI_TIMEOUT_SECONDS = 240.0
IMAGE_TYPES = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg"}


def decode_upload(data: bytes) -> str:
    """Decode an uploaded file as UTF-8, dropping a BOM and replacing invalid bytes."""
    return data.decode("utf-8-sig", errors="replace")


def upload_to_part(name: str, data: bytes) -> dict[str, Any]:
    """Turn one uploaded file into an evidence part for the API.

    Images (PNG/JPEG) become base64 with their type; anything else is read as text.
    Raises ValueError with a message for the user if an image is too big or not really an image.
    """
    extension = "." + name.lower().rsplit(".", 1)[-1] if "." in name else ""
    mime = IMAGE_TYPES.get(extension)
    if mime is None:
        return {"name": name, "content": decode_upload(data)}
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError(f"'{name}' is larger than 5 MB. Crop or resize the screenshot.")
    if not data.startswith(IMAGE_SIGNATURES[mime]):
        kind = "PNG" if mime == "image/png" else "JPEG"
        raise ValueError(f"'{name}' is not a valid {kind} image.")
    return {"name": name, "image_b64": base64.b64encode(data).decode("ascii"), "image_mime": mime}


class _State(Protocol):
    """What `collect_evidence` needs from st.session_state (or a plain dict in tests)."""

    def get(self, key: str, /) -> Any: ...


def collect_evidence(state: _State, key: str, brief: dict[str, Any]) -> list[dict[str, Any]]:
    """Read the evidence widgets (`state` is st.session_state). Empty items are left out."""
    entries: list[dict[str, Any]] = []
    for i, needed in enumerate(brief["evidence_needed"]):
        if state.get(f"skip_{key}_{i}"):
            reason = (state.get(f"skip_reason_{key}_{i}") or "").strip()
            entries.append(
                {
                    "checklist_item": needed["item"],
                    "content": "",
                    "source": "pasted",
                    "skipped": True,
                    "skip_reason": reason or None,
                }
            )
            continue
        pasted = state.get(f"text_{key}_{i}") or ""
        uploads = state.get(f"file_{key}_{i}") or []
        parts = [upload_to_part(u.name, u.getvalue()) for u in uploads]
        text_size = len(pasted) + sum(len(p.get("content", "")) for p in parts)
        if text_size > MAX_EVIDENCE_CONTENT_CHARS:
            raise ValueError(
                f"'{needed['item']}' is larger than 1 MB. Export a smaller time range."
            )
        if pasted.strip() or parts:
            entries.append(
                {
                    "checklist_item": needed["item"],
                    "content": pasted,
                    "parts": parts,
                    "source": "pasted" if not parts else f"uploaded:{len(parts)} file(s)",
                    "skipped": False,
                    "skip_reason": None,
                }
            )
    images = sum(1 for e in entries for p in e.get("parts", []) if "image_b64" in p)
    if images > MAX_IMAGES_PER_REQUEST:
        raise ValueError(f"At most {MAX_IMAGES_PER_REQUEST} images per check (you added {images}).")
    return entries


def parse_window_text(text: str) -> str | None:
    """Turn 'YYYY-MM-DD HH:MM' (UTC) into an ISO string ending in Z. Blank gives None."""
    text = text.strip()
    if not text:
        return None
    try:
        parsed = datetime.strptime(text, WINDOW_FORMAT)
    except ValueError as exc:
        raise ValueError(
            f"Use the format {WINDOW_HINT} (UTC), for example 2026-12-01 10:00"
        ) from exc
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")


def shorten(text: str, limit: int = 500) -> str:
    """Cut long text (e.g. an API error body) so it cannot flood the page."""
    return text if len(text) <= limit else text[:limit] + "..."


PROVIDER_NAMES = {"openai": "OpenAI", "nvidia": "NVIDIA"}


def _provider_name(provider: str) -> str:
    return PROVIDER_NAMES.get(provider, provider)


def llm_caption(info: dict[str, Any] | None, task: str = "answered") -> tuple[str, str] | None:
    """Say which AI did the work. Returns ("info" | "warning", text), or None if there is no info.

    `task` is the verb phrase: "answered" (default) or for example "images read".

    A fallback is a "warning" so it is hard to miss: the user should know OpenAI failed.
    """
    if not info:
        return None
    provider = info["provider"]
    if provider == "canned":
        return "info", "Using a canned sample answer (no AI key set)"
    if info.get("fallback_used"):
        failed = [a for a in info.get("attempts", []) if not a["ok"]]
        reasons = ", ".join(
            f"{_provider_name(a['provider'])} failed ({a['error']})" for a in failed
        )
        who = _provider_name(provider)
        return "warning", f"{reasons or 'The primary AI failed'}: {task} by the {who} fallback"
    return "info", f"{task.capitalize()} by {_provider_name(provider)}"


def show_llm_caption(info: dict[str, Any] | None, task: str = "answered") -> None:
    """Render `llm_caption` with Streamlit (no-op when there is nothing to show)."""
    caption = llm_caption(info, task)
    if caption is None:
        return
    kind, text = caption
    (st.warning if kind == "warning" else st.info)(text)


# --- trace mode ---------------------------------------------------------------------------

MAX_CONTEXT_CHARS = 5000
MAX_MESSAGE_CHARS = 2000


def build_trace_request(state: _State, key: str) -> dict[str, Any]:
    """Read the trace uploader and context box. Raises ValueError with a message for the user."""
    uploads = state.get(f"trace_files_{key}") or []
    if not uploads:
        raise ValueError("Upload at least one Langfuse trace (.json) first.")
    if len(uploads) > MAX_TRACE_FILES:
        raise ValueError(
            f"At most {MAX_TRACE_FILES} trace files at a time (you added {len(uploads)})."
        )
    context = (state.get(f"trace_ctx_{key}") or "").strip()
    if len(context) > MAX_CONTEXT_CHARS:
        raise ValueError(f"The context is longer than {MAX_CONTEXT_CHARS} characters. Shorten it.")
    traces: list[dict[str, str]] = []
    for upload in uploads:
        name = upload.name
        if name.lower().endswith(tuple(IMAGE_TYPES)):
            raise ValueError(f"'{name}' is an image. Trace mode needs the trace as a JSON file.")
        content = decode_upload(upload.getvalue())
        if len(content) > MAX_TRACE_FILE_CHARS:
            raise ValueError(f"'{name}' is larger than 2 MB. Export a smaller trace.")
        traces.append({"name": name, "content": content})
    return {"traces": traces, "context": context}


def build_chat_request(
    *,
    digest: str,
    summary: str,
    suspects: list[dict[str, Any]],
    context: str,
    turns: list[dict[str, Any]],
    message: str,
    source: str = "traces",
) -> dict[str, Any]:
    """The body for /trace-chat. Only role and text of the last turns go back to the API."""
    message = message.strip()
    if not message:
        raise ValueError("The message is empty.")
    if len(message) > MAX_MESSAGE_CHARS:
        raise ValueError(f"Keep the message under {MAX_MESSAGE_CHARS} characters.")
    history = [{"role": t["role"], "content": t["content"]} for t in turns[-MAX_CHAT_HISTORY:]]
    return {
        "digest": digest,
        "summary": summary,
        "suspects": suspects,
        "context": context,
        "history": history,
        "message": message,
        "source": source,
    }


def build_confirmed_culprit(
    suspect: dict[str, Any], traces: list[dict[str, Any]], turns: list[dict[str, Any]]
) -> dict[str, Any]:
    """What Phase 3 starts from: the chosen suspect, the sessions, and the engineer's own words."""
    sessions = list(dict.fromkeys(t["session_id"] for t in traces if t.get("session_id")))
    return {
        "stage": suspect["stage"],
        "observation_ids": list(suspect["observation_ids"]),
        "why": suspect["why"],
        "confidence": suspect["confidence"],
        "check_next": list(suspect["check_next"]),
        "session_ids": sessions,
        "engineer_notes": [t["content"] for t in turns if t["role"] == "user"],
    }


# --- RCA from the repository code ---------------------------------------------------------

# Reading the code and up to three AI calls, each of which may fail slowly on OpenAI first.
RCA_TIMEOUT_SECONDS = 600.0
MAX_HINTS_CHARS = 2000


def consent_text(repos: list[str], providers: list[str]) -> str:
    """The sentence next to the tick-box: what is read and who may receive code excerpts."""
    names = [_provider_name(p) for p in providers]
    if not names:
        who = "an AI provider"
    elif len(names) == 1:
        who = names[0]
    else:
        who = f"{names[0]} (and {', '.join(names[1:])} if {names[0]} fails)"
    return (
        f"I agree that code excerpts from {', '.join(repos)} are sent to {who}. "
        "Secrets are masked first. Nothing is written to Bitbucket or Jira."
    )


def build_rca_request(state: _State, key: str) -> dict[str, Any]:
    """The body for /rca. Raises ValueError with a message for the user."""
    culprit = state.get("confirmed_culprit")
    analysis = state.get("trace_analysis")
    if not culprit or not analysis:
        raise ValueError("Confirm the culprit first.")
    if not state.get(f"rca_consent_{key}"):
        raise ValueError("Tick the box to allow code excerpts to be sent to an AI provider first.")
    hints = (state.get(f"rca_hints_{key}") or "").strip()
    if len(hints) > MAX_HINTS_CHARS:
        raise ValueError(f"Keep the hints under {MAX_HINTS_CHARS} characters.")
    body: dict[str, Any] = {
        "culprit": culprit,
        "digest": analysis["digest"],
        "summary": analysis["summary"],
        "context": state.get("trace_context") or "",
        "hints": hints,
        "allow_code_to_ai": True,
    }
    branch = (state.get("code_branch") or "").strip()
    if branch:
        body["branch"] = branch  # the RCA reads the same branch as the brief
    return body


def build_brief_request(state: _State, key: str) -> dict[str, Any] | None:
    """The body for /brief, or None for the ticket-only brief. Raises ValueError for the user."""
    if not state.get("use_code"):
        return None
    if not state.get(f"brief_consent_{key}"):
        raise ValueError(
            "Tick the box to allow code excerpts to be sent to an AI provider, "
            "or untick 'Use the code' for a ticket-only brief."
        )
    hints = (state.get(f"brief_hints_{key}") or "").strip()
    if len(hints) > MAX_HINTS_CHARS:
        raise ValueError(f"Keep the hints under {MAX_HINTS_CHARS} characters.")
    return {
        "use_code": True,
        "allow_code_to_ai": True,
        "branch": (state.get("code_branch") or "").strip(),
        "hints": hints,
    }


def branch_options(listing: dict[str, Any]) -> list[str]:
    """Branch names for the picker: the configured default first, then each repo's, no repeats."""
    names: list[str] = []
    default = (listing.get("default_branch") or "").strip()
    if default:
        names.append(default)
    for repo in listing.get("repos", []):
        for branch in repo.get("branches", []):
            if branch["name"] not in names:
                names.append(branch["name"])
    return names


def branch_status_lines(status: dict[str, Any], branch: str) -> list[str]:
    """One line per repository: has the branch (and its commit), lacks it, or could not be read."""
    if not branch:
        return ["Each repository's default branch will be read."]
    lines: list[str] = []
    for repo in status.get("repos", []):
        name = repo["repo"]
        selected = repo.get("selected")
        if repo.get("error"):
            lines.append(f"❌ {name}: {repo['error']}")
        elif selected:
            commit = (selected.get("commit") or "")[:7] or "commit unknown"
            lines.append(f"✅ {name}: {commit}")
        else:
            lines.append(f"⚠️ {name}: this branch is not in this repository, so it is skipped.")
    return lines


def citation_label(citation: dict[str, Any]) -> str:
    """`repo/path:12-18` (or `:12` for one line)."""
    start, end = citation["start_line"], citation["end_line"]
    span = f"{start}" if start == end else f"{start}-{end}"
    return f"{citation['repo']}/{citation['path']}:{span}"


# --- ticket lists and the progress strip --------------------------------------------------

_BADGE_COLOURS = {"to do": "gray", "in progress": "blue", "done": "green"}
STEP_LABELS = ("Pick ticket", "Add evidence", "Confirm culprit", "Generate RCA")


def filter_tickets(tickets: list[dict[str, Any]], text: str) -> list[dict[str, Any]]:
    """Tickets whose key, title or project contains `text` (case-insensitive). Blank keeps all."""
    needle = text.strip().lower()
    if not needle:
        return tickets
    return [t for t in tickets if needle in f"{t['key']} {t['title']} {t['project']}".lower()]


def ticket_label(ticket: dict[str, Any]) -> str:
    return f"{ticket['key']} - {ticket['title']}"


def status_badge(status: str) -> str:
    """A Streamlit coloured badge for a Jira status."""
    normal = status.strip().lower().replace("-", " ").replace("_", " ")
    colour = _BADGE_COLOURS.get(normal, "orange") if normal else "gray"
    return f":{colour}-badge[{status.strip() or 'no status'}]"


def progress_steps(state: _State, key: str) -> list[tuple[str, str]]:
    """The four steps of the flow with "done" / "current" / "todo", from the session state.

    Only state that belongs to this ticket counts (trace state is kept per ticket).
    """
    traced = state.get("trace_key") == key
    evidence = (traced and state.get("trace_analysis") is not None) or (
        state.get("brief_key") == key and bool(state.get("evidence_result"))
    )
    confirmed = traced and bool(state.get("confirmed_culprit"))
    reported = traced and bool(state.get("rca_report"))
    flags = [True, evidence, confirmed, reported]
    current = next((i for i, done in enumerate(flags) if not done), None)
    return [
        (label, "done" if done else "current" if i == current else "todo")
        for i, (label, done) in enumerate(zip(STEP_LABELS, flags, strict=True))
    ]


_HINTS = {
    "Add evidence": (
        "Next: open a tab below, add evidence (Langfuse traces or checklist logs) and click "
        "Analyze traces or Check evidence."
    ),
    "Confirm culprit": (
        "Next: talk it through in the chat, pick the stage and click Confirm culprit."
    ),
    "Generate RCA": "Next: tick the consent box and click Generate RCA.",
}


def next_step_hint(steps: list[tuple[str, str]]) -> str:
    for label, status in steps:
        if status == "current":
            return _HINTS[label]
    return "All done: review the report and copy the Markdown into the Jira ticket."
