"""Term check: is a term in a report file of the OpenSearch index? A page of its own.

Nothing here uses tickets or AI. The page only calls the API's /term-check endpoints.
"""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

from rca_agent.agent.rca_markdown import neutralise
from rca_agent.ui.helpers import shorten
from rca_agent.ui.term_check_helpers import (
    TERM_CHECK_TIMEOUT_SECONDS,
    build_term_request,
    chunk_label,
    result_label,
)

API_URL = os.environ.get("RCA_API_URL", "http://localhost:8000")


def api(method: str, path: str, payload: dict[str, Any] | None = None, timeout: float = 30) -> Any:
    response = httpx.request(method, f"{API_URL}{path}", json=payload, timeout=timeout)
    response.raise_for_status()
    return response.json()


def show_error(exc: Exception) -> None:
    if isinstance(exc, httpx.HTTPStatusError):
        st.error(f"{exc.response.status_code}: {shorten(exc.response.text)}")
    else:
        st.error(f"Cannot reach the API at {API_URL}. Is uvicorn running? ({exc})")


def render_term(result: dict[str, Any]) -> None:
    with st.container(border=True):
        badge, name = st.columns([1, 6])
        badge.markdown(":green-badge[Found]" if result["found"] else ":red-badge[Not found]")
        name.code(result["term"], language=None, wrap_lines=True)
        st.markdown(f"**{result_label(result)}**")
        if result["variants_tried"] and result["method"] != "phrase":
            st.caption("Also tried: " + ", ".join(result["variants_tried"]))
        for match in result["matches"]:
            st.markdown(f"**{chunk_label(match['chunks'])}** · {neutralise(match['snippet'])}")
        shown = len(result["matches"])
        if result["match_count"] > shown:
            st.caption(f"Showing {shown} of {result['match_count']} matching chunks.")


def render_result(data: dict[str, Any]) -> None:
    if not data["file_found"]:
        st.warning(
            f"No file named '{data['file_name']}' is in the index. Check the spelling, or try "
            "the first part of the name (for example 70241)."
        )
        return
    if data["ambiguous_files"]:
        st.warning(data["warnings"][0] if data["warnings"] else "Several files match.")
        for name in data["ambiguous_files"]:
            st.markdown(f"- {name}")
        return
    terms = data["terms"]
    found = sum(1 for t in terms if t["found"])
    st.markdown(f"##### Results for {data['matched_file']}")
    cols = st.columns(2)
    cols[0].metric("Terms found", f"{found} of {len(terms)}")
    if data["chunks_scanned"] is not None:
        cols[1].metric("Chunks scanned", f"{data['chunks_scanned']}")
    for warning in data["warnings"]:
        st.warning(warning)
    for result in terms:
        render_term(result)


st.set_page_config(page_title="Term check", page_icon="🔍", layout="wide")
st.title("Term check")
st.caption(
    "Is a word or phrase in a report file? Type the file name and the terms; the page shows the "
    "chunks that contain each term. This reads the OpenSearch index only; no AI is used."
)

try:
    status = api("GET", "/term-check/status")
except Exception as exc:  # noqa: BLE001
    show_error(exc)
    st.stop()

configured = bool(status["configured"])
if not configured:
    st.info(
        "Term check is off. Set OPENSEARCH_URL, OPENSEARCH_USER and OPENSEARCH_PASSWORD in .env "
        "and restart the API."
    )

with st.container(border=True):
    file_name = st.text_input(
        "Report file name",
        key="tc_file",
        placeholder="70241.pdf",
        help="The exact name, or the first part of it (70241 finds 70241.pdf).",
    )
    terms_text = st.text_area(
        "Terms to look for (one per line)",
        key="tc_terms",
        height=140,
        placeholder="senior notes\nrevolving credit facility",
    )
    run = st.button("Check terms", type="primary", disabled=not configured)

if run:
    try:
        payload = build_term_request(file_name, terms_text)
    except ValueError as exc:
        st.error(str(exc))
    else:
        with st.spinner("Searching the index..."):
            try:
                st.session_state["tc_result"] = api(
                    "POST", "/term-check", payload, timeout=TERM_CHECK_TIMEOUT_SECONDS
                )
            except Exception as exc:  # noqa: BLE001
                st.session_state.pop("tc_result", None)
                show_error(exc)

if st.session_state.get("tc_result"):
    render_result(st.session_state["tc_result"])
