"""Streamlit entry point for the REBOUND replay app."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.presentation import apply_global_style


st.set_page_config(
    page_title="REBOUND Pit Wall",
    page_icon="🏁",
    layout="wide",
    initial_sidebar_state="collapsed",
)

apply_global_style()

pages = [
    st.Page("pages/pit_wall.py", title="Pit Wall", default=True),
    st.Page("pages/replay.py", title="Replay a stop"),
    st.Page("pages/season_results.py", title="Season results"),
    st.Page("pages/what_if.py", title="Try it yourself"),
    st.Page("pages/how_we_know.py", title="How we know"),
    st.Page("pages/why_lstm.py", title="Why the LSTM lost"),
]

page = st.navigation(pages, position="top")
page.run()
