"""Streamlit UI. Run: streamlit run src/rca_agent/ui/app.py (API must be running)."""

from __future__ import annotations

import os
from typing import Any

import httpx
import streamlit as st

API_URL = os.environ.get("RCA_API_URL", "http://localhost:8000")


def api(method: str, path: str) -> Any:
    resp = httpx.request(method, f"{API_URL}{path}", timeout=90.0)
    resp.raise_for_status()
    return resp.json()


def show_error(exc: Exception) -> None:
    if isinstance(exc, httpx.HTTPStatusError):
        st.error(f"{exc.response.status_code}: {exc.response.text}")
    else:
        st.error(f"Cannot reach the API at {API_URL}. Is uvicorn running? ({exc})")


st.set_page_config(page_title="Ticket RCA Agent", page_icon="🔎", layout="wide")
st.title("Ticket RCA Agent")

try:
    health = api("GET", "/health")
    tickets = api("GET", "/tickets")
except Exception as exc:  # noqa: BLE001
    show_error(exc)
    st.stop()

with st.sidebar:
    mode = "DEV (sample tickets)" if health["dev_mode"] else "Jira (read-only)"
    st.caption(f"Mode: **{mode}**")
    if not health["openai_configured"]:
        st.warning("No OPENAI_API_KEY: only tickets with a canned brief will work.")
    if not tickets:
        st.info("No To Do tickets found.")
        st.stop()
    labels = {f"{t['key']} - {t['title']}": t["key"] for t in tickets}
    choice = st.selectbox("To Do tickets", list(labels))
    key = labels[choice]
    analyze = st.button("Analyze ticket", type="primary", use_container_width=True)

if st.session_state.get("brief_key") != key:
    st.session_state.pop("brief", None)

if analyze:
    with st.spinner("Reading the ticket and preparing the brief..."):
        try:
            st.session_state["brief"] = api("POST", f"/tickets/{key}/brief")
            st.session_state["brief_key"] = key
        except Exception as exc:  # noqa: BLE001
            show_error(exc)

try:
    ticket = api("GET", f"/tickets/{key}")
except Exception as exc:  # noqa: BLE001
    show_error(exc)
    st.stop()

left, right = st.columns([1, 1])

with left:
    st.subheader(f"{ticket['key']}: {ticket['title']}")
    st.caption(f"Status: {ticket['status']}  |  Project: {ticket['project']}")
    with st.expander("Ticket description", expanded=False):
        st.text(ticket["description"] or "(empty)")
    with st.expander(f"Comments ({len(ticket['comments'])})", expanded=False):
        for c in ticket["comments"]:
            st.markdown(f"**{c['author']}** · {c['created']}")
            st.text(c["body"])

with right:
    brief = st.session_state.get("brief")
    if not brief:
        st.info("Pick a ticket and click **Analyze ticket**.")
    else:
        st.subheader("1. The problem, in simple words")
        st.write(brief["problem"])
        st.subheader("2. Expected solution")
        st.write(brief["expected_solution"])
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
        for i, e in enumerate(brief["evidence_needed"], start=1):
            with st.expander(f"{i}. {e['item']}", expanded=(i == 1)):
                st.caption(e["why"])
                for n, step in enumerate(e["steps"], start=1):
                    st.markdown(f"{n}. {step}")
        st.caption("Next (Phase 2): paste or upload this evidence so the agent can check it.")
