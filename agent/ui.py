"""Screen parts every page needs: data loading, the brief and the approval form."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from agent import common
from agent.llm import ModelError, OpenAIModel

ROOT = Path(__file__).resolve().parent.parent


def load_env() -> None:
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text().splitlines():
            key, sep, value = line.partition("=")
            if sep and not key.strip().startswith("#"):
                os.environ.setdefault(key.strip(), value.strip())


def md(text: str) -> str:
    """Stop dollar signs and markup in data or model text from being rendered."""
    return "".join("\\" + ch if ch in "\\`*_[]<>#|$~" else ch for ch in str(text))


def data(sample) -> pd.DataFrame:
    upload = st.sidebar.file_uploader("Your data (CSV)", type="csv", help="Columns are listed in the README.")
    if upload is None:
        st.info("Showing generated data with known answers. It is not a real business.")
        return sample()
    try:
        return pd.read_csv(upload, keep_default_na=False)
    except (ValueError, UnicodeDecodeError):
        st.error("That file could not be read as a CSV.")
        st.stop()


def brief(result: dict) -> None:
    facts = result["facts"]
    key = tuple(facts)
    if st.button("Write with the OpenAI API", disabled=not os.environ.get("OPENAI_API_KEY")):
        try:
            model = OpenAIModel(os.environ.get("AGENTS_MODEL", "gpt-6-luna"))
            st.session_state["brief"] = (key, common.brief(model, facts))
        except ModelError as exc:
            st.error(str(exc))
    saved = st.session_state.get("brief")
    out = saved[1] if saved and saved[0] == key else common.brief(None, facts)
    st.markdown(f"**{md(out['headline'])}**\n" + "\n".join(f"- {md(p)}" for p in out["points"]))
    st.caption("Written by the model; every figure was checked against the facts." if out["source"] == "model"
               else "Built from the figures. Add OPENAI_API_KEY to .env for a written brief.")


def approval(agent: str, result: dict) -> None:
    st.markdown(f"**{md(result['item'])}**")
    with st.form("decision", clear_on_submit=True):
        approver = st.text_input("Your name", max_chars=80)
        note = st.text_area("Note (required to reject)", max_chars=500)
        yes, no = st.columns(2)
        approve = yes.form_submit_button("Approve", type="primary")
        reject = no.form_submit_button("Reject")
    if approve or reject:
        try:
            common.record(agent, result["item"], "approved" if approve else "rejected", approver, note)
            st.success("Decision recorded. Nothing is sent to any other system.")
        except ValueError as exc:
            st.error(str(exc))
    log = common.history(agent)
    if log:
        st.dataframe(pd.DataFrame(log)[["at", "decision", "item", "approver", "note"]], hide_index=True)
