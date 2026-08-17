"""
Monitoring dashboard for the Recipe Cooking Assistant.

Reads logged conversations from SQLite (app/monitoring.py) and renders
charts covering usage, latency, retrieval method mix, and user feedback.

Run with:
    streamlit run app/dashboard.py
"""

import sys
from pathlib import Path

import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.monitoring import fetch_all

st.set_page_config(page_title="Recipe Assistant - Monitoring", page_icon="📊", layout="wide")
st.title("📊 Recipe Cooking Assistant - Monitoring Dashboard")

df = fetch_all()

if df.empty:
    st.info("No conversations logged yet. Chat with the app first (app/app.py).")
    st.stop()

df["datetime"] = pd.to_datetime(df["timestamp"], unit="s")
df["date"] = df["datetime"].dt.date

# --- Top-line metrics ---
col1, col2, col3, col4 = st.columns(4)
col1.metric("Total conversations", len(df))
col2.metric("Avg response time (s)", round(df["response_time_seconds"].mean(), 2))

feedback_given = df["feedback"].notna().sum()
col3.metric("Feedback given", f"{feedback_given} ({feedback_given / len(df):.0%})")

thumbs_up_rate = (df["feedback"] == 1).sum() / max(feedback_given, 1)
col4.metric("Thumbs-up rate", f"{thumbs_up_rate:.0%}" if feedback_given else "n/a")

st.divider()

chart_col1, chart_col2 = st.columns(2)

# Chart 1: conversations over time
with chart_col1:
    st.subheader("Conversations per day")
    daily_counts = df.groupby("date").size()
    st.bar_chart(daily_counts)

# Chart 2: response time distribution over time
with chart_col2:
    st.subheader("Response time over time")
    st.line_chart(df.set_index("datetime")["response_time_seconds"])

chart_col3, chart_col4 = st.columns(2)

# Chart 3: retrieval method usage
with chart_col3:
    st.subheader("Retrieval method used")
    method_counts = df["retrieval_method"].value_counts()
    st.bar_chart(method_counts)

# Chart 4: feedback breakdown
with chart_col4:
    st.subheader("Feedback breakdown")
    feedback_labels = df["feedback"].map({1: "👍 up", -1: "👎 down"}).fillna("no feedback")
    st.bar_chart(feedback_labels.value_counts())

# Chart 5: number of sources returned per answer
st.subheader("Number of sources per answer")
st.bar_chart(df["num_sources"].value_counts().sort_index())

# Bonus table: most recent conversations
st.divider()
st.subheader("Recent conversations")
st.dataframe(
    df[["datetime", "question", "answer", "retrieval_method", "response_time_seconds", "feedback"]]
    .sort_values("datetime", ascending=False)
    .head(20),
    use_container_width=True,
)
