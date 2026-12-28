"""Screen parts every page needs: data loading and the brief."""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from agent import chat, common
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


def _model_name() -> str:
    return os.environ.get("AGENTS_MODEL", "gpt-6-luna")


def connect():
    """The model for the chat, or None when no key is set."""
    return chat.connect(OpenAIModel, _model_name())


def brief(result: dict) -> None:
    facts = result["facts"]
    key = tuple(facts)
    if st.button("Write with the OpenAI API", disabled=not os.environ.get("OPENAI_API_KEY")):
        try:
            model = OpenAIModel(_model_name())
            st.session_state["brief"] = (key, common.brief(model, facts))
        except ModelError as exc:
            st.error(str(exc))
    saved = st.session_state.get("brief")
    out = saved[1] if saved and saved[0] == key else common.brief(None, facts)
    st.markdown(f"**{md(out['headline'])}**\n" + "\n".join(f"- {md(p)}" for p in out["points"]))
    st.caption("Written by the model; every figure was checked against the facts." if out["source"] == "model"
               else "Built from the figures. Add OPENAI_API_KEY to .env for a written brief.")
