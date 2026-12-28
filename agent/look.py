"""The shared look: a vermilion title band, outlined figure cards and condensed headings. Colours are in .streamlit/config.toml."""
import streamlit as st

STYLE = """<style>
.st-key-hero {background: #ff4a1c; border-radius: 16px; padding: 26px 32px 20px;}
.st-key-hero h1, .st-key-hero [data-testid="stCaptionContainer"] {color: #160a06; opacity: 1;}
.st-key-hero h1 {padding: 0 0 4px;}
.st-key-hero [data-testid="stCaptionContainer"] p {font-size: 1.05rem; color: #160a06;}
[data-testid="stMetricValue"] {font-family: "Sofia Sans Condensed", sans-serif; font-weight: 800; color: #c93308;}
[data-testid="stVerticalBlockBorderWrapper"]:has(> div [data-testid="stMetric"]) {border-color: #140e0c;}
[data-testid="stMetric"] {padding: 2px 0;}
[data-testid="stTabs"] [role="tablist"] {border-bottom: 3px solid #140e0c;}
[data-testid="stForm"] {border: 2px solid #140e0c; border-radius: 14px;}
</style>"""


def hero(title: str, caption: str, problem: str = "") -> None:
    st.html(STYLE)
    with st.container(key="hero"):
        st.title(title)
        st.caption(caption)
        if problem:
            st.caption(f"**Business problem:** {problem}")
