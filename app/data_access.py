"""Read only the committed app bundle and the frozen what-if model."""

from __future__ import annotations

import json
import sys
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
APP_DIR = Path(__file__).resolve().parent
APP_DATA = APP_DIR / "data"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


@st.cache_data(show_spinner=False)
def load_app_data() -> dict[str, Any]:
    return {
        "stops": pd.read_csv(
            APP_DATA / "stops.csv",
            dtype={"event_id": "string", "season": "string", "race_id": "string"},
        ),
        "laps": pd.read_csv(
            APP_DATA / "laps.csv",
            dtype={"event_id": "string", "season": "string"},
        ),
        "summary": json.loads((APP_DATA / "summary.json").read_text(encoding="utf-8")),
        "featured": json.loads((APP_DATA / "featured.json").read_text(encoding="utf-8")),
    }


@st.cache_data(show_spinner=False)
def load_what_if_features() -> pd.DataFrame:
    return pd.read_csv(
        APP_DATA / "what_if_features.csv",
        dtype={"event_id": "string"},
    )


@st.cache_data(show_spinner=False)
def load_team_colors() -> dict[str, str]:
    return json.loads((APP_DIR / "team_colors.json").read_text(encoding="utf-8"))


@st.cache_resource(show_spinner="Loading the frozen model...")
def load_frozen_huber_model():
    from src.models.persistence import load_model

    return load_model(ROOT / "models" / "final" / "HuberRidge")
