"""Streamlit app: `make app`."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import altair as alt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from agent import board, chat, core, decision, look, ui  # noqa: E402
from agent.common import DataError  # noqa: E402
from agent.notes import NOTES, PROBLEM, tip  # noqa: E402

st.set_page_config(page_title=core.NAME, page_icon="📮", layout="wide")
ui.load_env()
look.hero("Customer Feedback: Voice of Customer", "Read less, fix more: every message gets a topic and an owner, or waits for you.", PROBLEM)
scout = st.container()
frame = ui.data(st.cache_data(core.generate))
confidence = st.sidebar.slider("Send to a person below this confidence", 0.3, 0.95, 0.6, step=0.05,
                               help=tip("Send to a person below this confidence"))

# labels typed into the queue are kept for this session and teach the next run
mine = st.session_state.setdefault("labels", {})
if mine and {"message_id", "label"} <= set(frame.columns):
    frame = frame.copy()
    frame["label"] = frame["message_id"].map(mine).fillna(frame["label"])
try:
    result = st.cache_data(core.run)(frame, confidence)
except (DataError, ValueError) as exc:
    st.error(str(exc))
    st.stop()

table, messages = result["table"], result["messages"]
for column, row in zip(st.columns(len(table)), table.itertuples()):
    card = column.container(border=True)
    card.metric(row.topic.title(), f"{row.messages_all_weeks:,}", help=tip("Topic"))
    card.caption(f"{row.owner} · " + (":red[**rising**]" if row.rising else "steady"))

decide_tab, explore_tab = st.tabs(["Decide", "Explore the data"])
with decide_tab:
    names = {r.topic: f"{r.topic.title()} (rising)" if r.rising else r.topic.title() for r in table.itertuples()}
    subject = st.selectbox("Decide about", list(names), format_func=names.get)
    solved = board.board(decision.build(result, subject))

with explore_tab:
    st.subheader("Messages per week", help=tip("Messages per week"))
    weekly = messages[~messages["needs_review"]].groupby(["week", "topic"], as_index=False).size()
    st.altair_chart(alt.Chart(weekly).mark_line(point=True, strokeWidth=2, color="#d93a10").encode(
        x=alt.X("week:O", title="Week", axis=alt.Axis(labelAngle=0)), y=alt.Y("size:Q", title="Messages"),
        tooltip=["topic", "week", "size"]).properties(width=130, height=130).facet(
        column=alt.Column("topic:N", sort=list(table["topic"]), title=None)))

    inbox, queue = st.columns([2, 3])
    with inbox:
        st.subheader("Read a topic", help=tip("Read a topic"))
        topic = st.radio("Topic", list(table["topic"]), horizontal=True)
        latest = messages[(messages["topic"] == topic) & ~messages["needs_review"]].sort_values("week", ascending=False)
        with st.container(height=380):
            for row in latest.head(25).itertuples():
                st.markdown(f"> {ui.md(row.text)}")
                st.caption(f"Week {int(row.week)} · order ${row.order_value:,.0f}")
    with queue:
        waiting = messages[messages["needs_review"]]
        st.subheader(f"Waiting for you ({len(waiting):,})", help=tip("Waiting for you"))
        st.caption("Pick a topic for any of these. The classifier learns from your choices.")
        edited = st.data_editor(
            waiting[["message_id", "text", "label"]].head(50), hide_index=True, height=340, width="stretch",
            disabled=["message_id", "text"],
            column_config={"label": st.column_config.SelectboxColumn("Your topic", options=list(core.TOPICS))})
        if st.button("Learn from my labels"):
            picked = {r.message_id: r.label for r in edited.itertuples() if r.label in core.TOPICS}
            if picked:
                mine.update(picked)
                st.rerun()
            st.warning("Choose a topic for at least one message first.")

    st.divider()
    st.subheader("Weekly brief", help=tip("Weekly brief"))
    ui.brief(result)

figures = {r.topic.title(): f"{r.messages_all_weeks:,} messages ({'rising' if r.rising else 'steady'}, owner: {r.owner})" for r in table.itertuples()}
figures["Waiting for you"] = f"{len(waiting):,}"
with scout:
    chat.render(solved, NOTES, figures, PROBLEM, result["facts"], ui.connect())
