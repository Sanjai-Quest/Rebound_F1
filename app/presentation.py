"""Plain-language pages and shared visuals for the replay app."""

from __future__ import annotations

import html
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.data_access import (
    load_app_data,
    load_frozen_huber_model,
    load_team_colors,
    load_what_if_features,
)
from app.what_if import (
    ORDER_TO_COMPOUND,
    apply_what_if_changes,
    at_real_values,
    predict_with_contributions,
)


MODEL_SPECS = (
    ("huber_ridge", "Huber ridge", "Huber ridge (the winner)", "#FF1E1E"),
    ("b1", "B1", "Baseline (always guess the usual)", "#8A8A99"),
    ("mlp", "MLP", "MLP", "#FF8000"),
    ("e1_event_ridge", "E1 event ridge", "Event ridge", "#38B6FF"),
    ("e2_event_lstm", "E2 event LSTM", "Event LSTM", "#B138DD"),
    ("rnn_v4", "RNN V4 rollout", "RNN V4", "#00D2BE"),
    ("lstm_v4", "LSTM V4 rollout", "LSTM V4", "#FFD12E"),
    ("bl_e2", "BL-E2", "Huber + event LSTM", "#A78BFA"),
    ("bl_rnn", "BL-RNN", "Huber + RNN V4", "#60A5FA"),
)
MODEL_NAME = {slug: name for slug, name, _, _ in MODEL_SPECS}
MODEL_FRIENDLY = {slug: friendly for slug, _, friendly, _ in MODEL_SPECS}
MODEL_COLOR = {slug: color for slug, _, _, color in MODEL_SPECS}
SEASON_LABELS = {
    "2024": "2024 · validation",
    "2025": "2025 · first test",
    "2026": "2026 · final test",
}
HELP_TEXT = {
    "MAE": "The average miss, in seconds per lap.",
    "baseline": "A simple reference that always guesses the usual gain.",
    "Huber ridge": "A linear model that weighs 38 facts about the stop.",
    "LSTM": "A neural network that reads laps in order.",
    "out-lap": "The lap after the driver leaves the pit lane.",
    "compound": "The tyre type: soft, medium or hard.",
}
FEATURE_LABELS = {
    "old_compound_ord": "Old tyre type",
    "new_compound_ord": "New tyre type",
    "compound_step": "Change in tyre type",
    "old_is_soft": "Old tyre was soft",
    "old_is_medium": "Old tyre was medium",
    "old_is_hard": "Old tyre was hard",
    "new_is_soft": "New tyre is soft",
    "new_is_medium": "New tyre is medium",
    "new_is_hard": "New tyre is hard",
    "old_tyre_age": "Old tyre age",
    "replacement_tyre_age": "Replacement tyre age",
    "new_tyre_fresh": "New tyres are fresh",
    "same_compound": "Same tyre type",
    "previous_lap_1": "First lap on old tyres",
    "previous_lap_2": "Second lap on old tyres",
    "previous_lap_3": "Third lap on old tyres",
    "previous_mean_pace": "Pace on old tyres",
    "previous_std": "Variation on old tyres",
    "previous_slope": "Pace trend on old tyres",
    "old_stint_clean_laps": "Clean laps on old tyres",
    "stint_best_clean_lap": "Best lap on old tyres",
    "stint_loss_s": "Time lost as tyres wore",
    "old_stint_deg_slope_s_per_lap": "Tyre wear trend",
    "pit_lane_time_s": "Pit-lane time",
    "out_lap_time_s": "Out-lap time",
    "out_lap_vs_prev_mean_s": "Out-lap versus old pace",
    "pit_window_yellow": "Yellow flag near stop",
    "pit_in_lap": "Pit-in lap",
    "position_at_outlap": "Position after stop",
    "gap_ahead_at_outlap_s": "Gap to car ahead",
    "race_ctx_n": "Earlier stops in this race",
    "race_ctx_median_delta": "Usual gain in this race",
    "circuit_prior_n": "Earlier stops at this circuit",
    "circuit_prior_median_delta": "Usual gain at this circuit",
    "track_temp": "Track temperature",
    "air_temp": "Air temperature",
    "humidity": "Humidity",
    "track_temp_change_5": "Recent track temperature change",
}


def apply_global_style() -> None:
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Titillium+Web:wght@400;600;700;900&display=swap');
        :root { --red:#FF1E1E; --panel:#1A1A22; --ink:#F2F2F2; --muted:#8A8A99; }
        html, body, [class*="css"] { font-family:'Titillium Web',Arial,sans-serif; }
        .stApp {
          color:var(--ink);
          background-color:#0F0F14;
          background-image:
            repeating-linear-gradient(135deg,rgba(255,255,255,.018) 0 2px,transparent 2px 6px),
            linear-gradient(180deg,#0F0F14 0%,#111117 100%);
        }
        [data-testid="stHeader"] { background:rgba(15,15,20,.94); }
        [data-testid="stAppViewContainer"] .main .block-container {
          max-width:1420px; padding-top:1.1rem; padding-bottom:2.5rem;
        }
        h1,h2,h3 { color:#F2F2F2; letter-spacing:.01em; }
        p,li,label,span { color:inherit; }
        .page-head {
          position:relative; overflow:hidden; background:#1A1A22; border:1px solid #30303A;
          border-radius:12px; padding:1.1rem 1.25rem 1.15rem; margin:.4rem 0 1.1rem;
        }
        .page-head:after {
          content:""; position:absolute; right:1rem; top:1rem; width:54px; height:36px;
          opacity:.28; background-color:#F2F2F2;
          background-image:conic-gradient(#0F0F14 25%,transparent 0 50%,#0F0F14 0 75%,transparent 0);
          background-size:18px 18px;
        }
        .eyebrow { color:#FF1E1E; font-weight:900; letter-spacing:.14em; text-transform:uppercase; font-size:.75rem; }
        .page-head h1 { margin:.12rem 3.5rem .25rem 0; font-size:clamp(1.7rem,4vw,2.4rem); line-height:1.05; }
        .page-head p { color:#B9B9C4; margin:0; max-width:70rem; }
        .kerb-divider { height:6px; border-radius:3px; margin:.8rem 0 1.2rem;
          background:repeating-linear-gradient(135deg,#FF1E1E 0 14px,#F2F2F2 14px 28px); }
        .stat-card {
          min-height:125px; background:#1A1A22; border:1px solid #34343F; border-top:3px solid #FF1E1E;
          border-radius:10px; padding:1rem 1.1rem; margin:.25rem 0 .7rem;
        }
        .stat-value { color:#F2F2F2; font-size:clamp(1.65rem,4vw,2.25rem); font-weight:900;
          font-variant-numeric:tabular-nums; line-height:1.1; }
        .stat-label { color:#B9B9C4; font-size:.95rem; margin-top:.4rem; }
        .panel {
          background:#1A1A22; border:1px solid #34343F; border-radius:10px; padding:.9rem 1rem;
          margin:.25rem 0 .7rem;
        }
        .driver-line { display:flex; align-items:center; gap:.55rem; }
        .team-stripe { width:5px; height:30px; border-radius:4px; display:inline-block; }
        .compound-ring {
          width:35px; height:35px; border:4px solid; border-radius:50%; display:inline-flex;
          align-items:center; justify-content:center; font-weight:900; margin:0 .2rem;
        }
        .tower-row {
          display:grid; grid-template-columns:2.3rem .28rem minmax(9rem,1fr) minmax(6.5rem,auto) auto;
          align-items:center; gap:.65rem; background:#1A1A22; border:1px solid #34343F;
          border-radius:7px; padding:.55rem .65rem; margin:.28rem 0;
        }
        .tower-pos { color:#8A8A99; font-size:.82rem; font-variant-numeric:tabular-nums; }
        .tower-stripe { height:30px; border-radius:3px; }
        .tower-name { font-weight:700; line-height:1.05; }
        .tower-tech { color:#8A8A99; font-size:.76rem; margin-top:.16rem; }
        .tower-value { text-align:right; font-weight:700; font-variant-numeric:tabular-nums; white-space:nowrap; }
        .accuracy-badge { border-radius:999px; padding:.18rem .5rem; color:#0F0F14; font-size:.72rem;
          font-weight:900; white-space:nowrap; }
        .actual-row { border-color:#F2F2F2; }
        .footer-note { color:#8A8A99; font-size:.76rem; border-top:1px solid #34343F; padding-top:.7rem; margin-top:1.5rem; }
        .plain-callout { border-left:4px solid #FF1E1E; padding:.7rem .9rem; background:#1A1A22;
          border-radius:0 8px 8px 0; }
        .timeline-card { background:#1A1A22; border:1px solid #34343F; border-radius:9px;
          padding:.8rem; min-height:150px; }
        .timeline-card strong { display:block; color:#FF1E1E; font-size:.78rem; letter-spacing:.1em;
          text-transform:uppercase; margin-bottom:.3rem; }
        .help-row { display:flex; align-items:center; gap:.3rem; }
        .muted { color:#8A8A99; }
        @media (max-width:640px) {
          [data-testid="stAppViewContainer"] .main .block-container { padding-left:.65rem; padding-right:.65rem; }
          [data-testid="stHorizontalBlock"] { flex-wrap:wrap !important; gap:.35rem !important; }
          [data-testid="column"] { flex:1 1 100% !important; min-width:100% !important; }
          .tower-row { grid-template-columns:1.8rem .22rem minmax(6rem,1fr) auto; gap:.4rem; padding:.45rem; }
          .tower-badge-cell { grid-column:3 / 5; justify-self:end; }
          .page-head:after { right:.5rem; top:.65rem; width:36px; height:24px; background-size:12px 12px; }
          .timeline-card { min-height:unset; }
          .stat-card { min-height:unset; }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def page_heading(eyebrow: str, title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <section class="page-head">
          <div class="eyebrow">{html.escape(eyebrow)}</div>
          <h1>{html.escape(title)}</h1>
          <p>{html.escape(subtitle)}</p>
        </section>
        <div class="kerb-divider"></div>
        """,
        unsafe_allow_html=True,
    )


def page_footer() -> None:
    st.markdown(
        '<div class="footer-note">Unofficial fan project. Not affiliated with Formula 1, '
        'the FIA or any team. Timing data: TracingInsights (MIT / Apache-2.0).</div>',
        unsafe_allow_html=True,
    )


def technical_help(term: str) -> None:
    with st.popover("?", help=f"Plain meaning of {term}"):
        st.markdown(f"**{term}:** {HELP_TEXT[term]}")


def heading_with_help(title: str, term: str) -> None:
    left, right = st.columns([.94, .06], vertical_alignment="center")
    with left:
        st.subheader(title)
    with right:
        technical_help(term)


def _error_color(error: float) -> str:
    if error <= 0.25:
        return "#B138DD"
    if error <= 0.5:
        return "#00D26A"
    if error <= 1.0:
        return "#FFD12E"
    return "#FF1E1E"


def _accuracy_legend() -> None:
    entries = (
        ("0–0.25 s per lap", "#B138DD"),
        ("0.25–0.5 s per lap", "#00D26A"),
        ("0.5–1.0 s per lap", "#FFD12E"),
        ("Over 1.0 s per lap", "#FF1E1E"),
    )
    st.markdown(
        '<div style="display:flex;flex-wrap:wrap;gap:.45rem .8rem;margin:.5rem 0 1rem">'
        + "".join(
            f'<span style="font-size:.75rem"><i style="display:inline-block;width:9px;height:9px;'
            f'border-radius:50%;background:{color};margin-right:.3rem"></i>{label}</span>'
            for label, color in entries
        )
        + "</div>",
        unsafe_allow_html=True,
    )


def _format_delta(value: float) -> str:
    return f"{value:+.2f} s per lap"


def _format_pace(value: float) -> str:
    verb = "faster" if value < 0 else "slower" if value > 0 else "at the same pace"
    if value == 0:
        return verb
    return f"{abs(value):.2f} s per lap {verb}"


def _metric_card(value: str, label: str) -> str:
    return (
        '<div class="stat-card"><div class="stat-value">'
        + html.escape(value)
        + '</div><div class="stat-label">'
        + html.escape(label)
        + "</div></div>"
    )


def _team_driver(team: str, driver: str, colors: dict[str, str]) -> None:
    color = colors.get(team, "#8A8A99")
    st.markdown(
        f'<div class="driver-line"><span class="team-stripe" style="background:{color}"></span>'
        f'<strong>{html.escape(driver)}</strong><span class="muted">{html.escape(team)}</span></div>',
        unsafe_allow_html=True,
    )


def _compound_ring(compound: str) -> str:
    colors = {"SOFT": "#FF3333", "MEDIUM": "#FFD12E", "HARD": "#F0F0F0"}
    letters = {"SOFT": "S", "MEDIUM": "M", "HARD": "H"}
    color = colors[compound]
    return (
        f'<span class="compound-ring" style="border-color:{color};color:{color}" '
        f'title="{compound}">{letters[compound]}</span>'
    )


def _model_tower(stop: pd.Series) -> None:
    st.markdown("#### Model timing tower")
    st.caption("Ranked by the size of the miss for this stop. ACTUAL stays at the top.")
    actual = float(stop["actual_s_per_lap"])
    actual_html = (
        '<div class="tower-row actual-row">'
        '<div class="tower-pos">—</div><div class="tower-stripe" style="background:#F2F2F2"></div>'
        '<div><div class="tower-name">ACTUAL</div><div class="tower-tech">what happened</div></div>'
        f'<div class="tower-value">{html.escape(_format_delta(actual))}</div>'
        '<div class="tower-badge-cell"><span class="accuracy-badge" '
        f'style="background:#F2F2F2">REFERENCE</span></div></div>'
    )
    ordered = []
    for slug, name, friendly, color in MODEL_SPECS:
        prediction = float(stop[f"pred_{slug}_s_per_lap"])
        error = float(stop[f"abs_error_{slug}_s_per_lap"])
        ordered.append((error, name, slug, friendly, color, prediction))
    ordered.sort(key=lambda item: (item[0], item[1]))
    rows = [actual_html]
    for position, (error, name, slug, friendly, color, prediction) in enumerate(ordered, start=1):
        technical = name if friendly == name else name
        rows.append(
            '<div class="tower-row">'
            f'<div class="tower-pos">{position:02d}</div>'
            f'<div class="tower-stripe" style="background:{color}"></div>'
            f'<div><div class="tower-name">{html.escape(friendly)}</div>'
            f'<div class="tower-tech">{html.escape(technical)}</div></div>'
            f'<div class="tower-value">{html.escape(_format_delta(prediction))}</div>'
            '<div class="tower-badge-cell"><span class="accuracy-badge" '
            f'style="background:{_error_color(error)}">{error:.2f} s per lap miss</span></div>'
            "</div>"
        )
    st.markdown("".join(rows), unsafe_allow_html=True)
    _accuracy_legend()
    technical_help("baseline")
    st.caption("B1 is the baseline. Its guess is the same for every stop in a season.")
    technical_help("Huber ridge")
    technical_help("LSTM")


def _lap_chart(stop: pd.Series, event_laps: pd.DataFrame) -> None:
    laps = event_laps.sort_values("lap_number", kind="mergesort").copy()
    reference = laps.loc[laps["role"].eq("pre_window"), "lap_time_s"].to_numpy(dtype=float)
    target = laps.loc[laps["role"].eq("target"), "lap_time_s"].to_numpy(dtype=float)
    if len(reference) != 3 or len(target) != 2:
        raise ValueError(f"{stop['event_id']} has an incomplete replay window")
    pre_average = float(np.mean(reference))
    target_average = float(np.mean(target))
    actual_change = float(stop["actual_s_per_lap"])
    if abs((target_average - pre_average) - actual_change) >= 1e-9:
        raise ValueError(f"{stop['event_id']} lap chart does not match the committed target")

    fig = go.Figure()
    role_style = {
        "history": ("Earlier laps", "#8A8A99", "circle"),
        "pre_window": ("Reference laps", "#FF1E1E", "circle"),
        "in_lap": ("In-lap · pit lane", "#5C5C66", "x"),
        "out_lap": ("Out-lap · pit lane", "#777783", "x"),
        "target": ("Target laps", "#00D26A", "circle"),
    }
    for role, (label, color, symbol) in role_style.items():
        group = laps.loc[laps["role"].eq(role)]
        if group.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=group["lap_number"],
                y=group["lap_time_s"],
                mode="lines+markers",
                name=label,
                line={"color": color, "width": 1.2},
                marker={"color": color, "size": 8, "symbol": symbol},
                customdata=np.column_stack(
                    [group["compound"].astype(str), group["role"].astype(str)]
                ),
                hovertemplate=(
                    "Lap %{x}<br>%{y:.3f} s<br>Tyre %{customdata[0]}"
                    "<br>%{customdata[1]}<extra></extra>"
                ),
            )
        )
    x_min, x_max = int(laps["lap_number"].min()), int(laps["lap_number"].max())
    fig.add_trace(
        go.Scatter(
            x=[x_min, x_max],
            y=[pre_average, pre_average],
            mode="lines",
            name="Pre-stop average",
            line={"color": "#FF1E1E", "dash": "dash", "width": 2},
            hovertemplate="Pre-stop average: %{y:.3f} s<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[x_min, x_max],
            y=[target_average, target_average],
            mode="lines",
            name="Actual post-stop average",
            line={"color": "#00D26A", "width": 2},
            hovertemplate="Actual post-stop average: %{y:.3f} s<extra></extra>",
        )
    )
    model_midpoint = float(laps.loc[laps["role"].eq("target"), "lap_number"].mean())
    for index, (slug, name, _, color) in enumerate(MODEL_SPECS):
        prediction = float(stop[f"pred_{slug}_s_per_lap"])
        x_position = model_midpoint + (index - 4) * 0.035
        fig.add_trace(
            go.Scatter(
                x=[x_position],
                y=[pre_average + prediction],
                mode="markers",
                name=f"{name} guess",
                marker={"color": color, "size": 10, "symbol": "diamond"},
                customdata=[[prediction]],
                hovertemplate=(
                    f"{name}<br>Predicted post-stop average: %{{y:.3f}} s"
                    "<br>Predicted pace change: %{customdata[0]:+.3f} s per lap<extra></extra>"
                ),
            )
        )
    fig.update_layout(
        height=420,
        margin={"l": 8, "r": 8, "t": 22, "b": 85},
        paper_bgcolor="#1A1A22",
        plot_bgcolor="#1A1A22",
        font={"color": "#F2F2F2", "family": "Titillium Web, Arial, sans-serif"},
        xaxis={"title": "Lap number", "gridcolor": "#34343F", "dtick": 1},
        yaxis={"title": "Lap time (seconds)", "gridcolor": "#34343F"},
        legend={"orientation": "h", "y": -0.28, "x": 0},
        hoverlabel={"bgcolor": "#0F0F14", "font_color": "#F2F2F2"},
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption(
        "The dashed line is the three-lap reference. The solid line is the actual "
        "two-lap average. Diamonds show each model's predicted average."
    )


def render_pit_wall() -> None:
    data = load_app_data()
    summary = data["summary"]["seasons"]["2026"]
    page_heading(
        "REBOUND · PIT WALL",
        "A stop, replayed",
        "See what the models expected after a tyre change, then compare it with the laps that followed.",
    )
    st.markdown(
        "After a pit stop, how much faster will the driver be on fresh tyres? "
        "REBOUND predicts it the moment the car finishes its out-lap."
    )
    columns = st.columns(3)
    cards = (
        (
            f"{summary['within_0_5_percent']}%",
            "of stops predicted within 0.5 s per lap",
        ),
        (
            f"{summary['mae_better_than_b1_s_per_lap']:.2f} s",
            "per lap better than guessing the usual gain",
        ),
        (
            f"{summary['n_stops']} stops · {summary['n_races']} races",
            "never seen in training",
        ),
    )
    for column, (value, label) in zip(columns, cards):
        with column:
            st.markdown(_metric_card(value, label), unsafe_allow_html=True)

    heading_with_help("How to read this", "out-lap")
    st.markdown(
        """
        <div class="panel">
          <svg viewBox="0 0 900 145" width="100%" role="img" aria-label="Three reference laps, a pit stop, an out-lap, and two target laps">
            <line x1="62" y1="72" x2="840" y2="72" stroke="#555562" stroke-width="4"/>
            <circle cx="128" cy="72" r="13" fill="#FF1E1E"/><circle cx="236" cy="72" r="13" fill="#FF1E1E"/>
            <circle cx="344" cy="72" r="13" fill="#FF1E1E"/>
            <rect x="430" y="46" width="58" height="52" rx="8" fill="#5C5C66"/>
            <circle cx="578" cy="72" r="13" fill="#777783"/>
            <circle cx="700" cy="72" r="14" fill="#00D26A"/><circle cx="808" cy="72" r="14" fill="#00D26A"/>
            <text x="128" y="124" text-anchor="middle" fill="#F2F2F2" font-size="16">3 reference laps</text>
            <text x="459" y="124" text-anchor="middle" fill="#F2F2F2" font-size="16">pit stop</text>
            <text x="578" y="124" text-anchor="middle" fill="#F2F2F2" font-size="16">out-lap</text>
            <text x="754" y="124" text-anchor="middle" fill="#F2F2F2" font-size="16">2 target laps</text>
            <text x="754" y="32" text-anchor="middle" fill="#00D26A" font-size="15">pace change</text>
          </svg>
          <div>Negative means faster after the stop. Positive means slower.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(
        "The target is the average of the first two full laps after the out-lap, "
        "minus the average of the three clean laps before pit-in."
    )

    featured = data["featured"]["2026"]
    selected = [item for item in featured if item["key"] in {"spot_on", "big_miss", "lstm_disagreement"}]
    st.subheader("Replay a featured 2026 stop")
    button_columns = st.columns(3)
    for column, item in zip(button_columns, selected):
        with column:
            stop = data["stops"].set_index("event_id").loc[item["event_id"]]
            st.markdown(
                f'<div class="panel"><b>{html.escape(item["label"])}</b><br>'
                f'<span class="muted">{html.escape(str(stop["race_name"]))} · '
                f'{html.escape(str(stop["driver_code"]))}</span></div>',
                unsafe_allow_html=True,
            )
            if st.button(f"Open {item['label']}", key=f"featured_{item['key']}", use_container_width=True):
                st.session_state["replay_event_id"] = item["event_id"]
                st.session_state["replay_season"] = "2026"
                for key in ("replay_race", "replay_driver", "replay_stop"):
                    st.session_state.pop(key, None)
                st.switch_page("pages/replay.py")
    page_footer()

def render_replay() -> None:
    data = load_app_data()
    stops = data["stops"]
    features_by_id = stops.set_index("event_id", drop=False)
    default_feature = next(
        item for item in data["featured"]["2026"] if item["key"] == "spot_on"
    )
    wanted_id = str(st.session_state.get("replay_event_id", default_feature["event_id"]))
    if wanted_id not in features_by_id.index:
        wanted_id = default_feature["event_id"]
    wanted = features_by_id.loc[wanted_id]
    page_heading(
        "REPLAY",
        "One stop, every guess",
        "Choose a season, race and driver. The saved predictions stay unchanged.",
    )

    season_options = ["2024", "2025", "2026"]
    default_season = str(st.session_state.get("replay_season", wanted["season"]))
    season = st.selectbox(
        "Season",
        season_options,
        index=season_options.index(default_season),
        key="replay_season",
        format_func=lambda value: SEASON_LABELS[value],
    )
    for column, item in zip(st.columns(4), data["featured"].get(season, [])):
        with column:
            if st.button(item["label"], key=f"replay_chip_{item['key']}_{season}", use_container_width=True):
                st.session_state["replay_event_id"] = item["event_id"]
                st.session_state["replay_season"] = season
                for key in ("replay_race", "replay_driver", "replay_stop"):
                    st.session_state.pop(key, None)
                st.rerun()

    season_stops = stops.loc[stops["season"].astype(str).eq(season)].copy()
    race_names = (
        season_stops[["race_id", "race_name"]]
        .drop_duplicates()
        .sort_values("race_name", kind="mergesort")
    )
    race_ids = race_names["race_id"].astype(str).tolist()
    wanted_race = str(wanted["race_id"]) if str(wanted["season"]) == season else race_ids[0]
    if wanted_race not in race_ids:
        wanted_race = race_ids[0]
    selected_race = st.selectbox(
        "Race",
        race_ids,
        index=race_ids.index(wanted_race),
        key="replay_race",
        format_func=lambda value: str(
            race_names.loc[race_names["race_id"].astype(str).eq(value), "race_name"].iloc[0]
        ),
    )
    race_stops = season_stops.loc[season_stops["race_id"].astype(str).eq(selected_race)]
    driver_codes = sorted(race_stops["driver_code"].astype(str).unique())
    wanted_driver = (
        str(wanted["driver_code"])
        if str(wanted["season"]) == season and str(wanted["race_id"]) == selected_race
        else driver_codes[0]
    )
    if wanted_driver not in driver_codes:
        wanted_driver = driver_codes[0]
    driver = st.selectbox(
        "Driver",
        driver_codes,
        index=driver_codes.index(wanted_driver),
        key="replay_driver",
    )
    driver_stops = race_stops.loc[race_stops["driver_code"].astype(str).eq(driver)].sort_values(
        "pit_in_lap", kind="mergesort"
    )
    event_ids = driver_stops["event_id"].astype(str).tolist()
    wanted_stop = wanted_id if wanted_id in event_ids else event_ids[0]
    event_id = st.selectbox(
        "Stop",
        event_ids,
        index=event_ids.index(wanted_stop),
        key="replay_stop",
        format_func=lambda value: f"Pit-in lap {int(features_by_id.loc[value, 'pit_in_lap'])}",
    )
    stop = features_by_id.loc[event_id]
    st.session_state["replay_event_id"] = event_id

    st.markdown("### Stop details")
    team_colors = load_team_colors()
    columns = st.columns([1.2, 1.1, 1.3, 1.2])
    with columns[0]:
        _team_driver(str(stop["team"]), str(stop["driver_code"]), team_colors)
        st.caption(str(stop["race_name"]))
    with columns[1]:
        st.markdown(f"**Pit-in lap**  \n{int(stop['pit_in_lap'])}")
    with columns[2]:
        st.markdown(
            f"**Tyre change**  \n{_compound_ring(str(stop['old_compound']))} "
            f"→ {_compound_ring(str(stop['new_compound']))}",
            unsafe_allow_html=True,
        )
        technical_help("compound")
    with columns[3]:
        st.markdown(f"**Old tyre age**  \n{int(round(float(stop['old_tyre_age_laps'])))} laps")

    event_laps = data["laps"].loc[data["laps"]["event_id"].astype(str).eq(event_id)]
    heading_with_help("Lap times and predicted pace", "out-lap")
    _lap_chart(stop, event_laps)

    huber = float(stop["pred_huber_ridge_s_per_lap"])
    actual = float(stop["actual_s_per_lap"])
    lstm = float(stop["pred_lstm_v4_s_per_lap"])
    st.markdown(
        '<div class="plain-callout">'
        f'Huber ridge expected {html.escape(str(stop["driver_code"]))} to go '
        f'{html.escape(_format_pace(huber))} on fresh tyres. The driver went '
        f'{html.escape(_format_pace(actual))}; the miss was '
        f'{abs(huber - actual):.2f} s per lap. LSTM V4 expected '
        f'{html.escape(_format_pace(lstm))}.</div>',
        unsafe_allow_html=True,
    )
    _model_tower(stop)
    page_footer()


def _timing_tower_by_mae(summary: dict[str, Any]) -> None:
    ordered = sorted(
        (
            (
                values["mae_s_per_lap"],
                slug,
                name,
                friendly,
                MODEL_COLOR[slug],
            )
            for slug, name, friendly, _ in MODEL_SPECS
            for values in [summary["models"][slug]]
        ),
        key=lambda item: (item[0], item[2]),
    )
    for position, (mae, slug, name, friendly, color) in enumerate(ordered, start=1):
        st.markdown(
            '<div class="tower-row">'
            f'<div class="tower-pos">{position:02d}</div>'
            f'<div class="tower-stripe" style="background:{color}"></div>'
            f'<div><div class="tower-name">{html.escape(friendly)}</div>'
            f'<div class="tower-tech">{html.escape(name)}</div></div>'
            f'<div class="tower-value">{mae:.3f} s per lap</div>'
            '<div class="tower-badge-cell"><span class="accuracy-badge" '
            f'style="background:#34343F;color:#F2F2F2">average miss</span></div></div>',
            unsafe_allow_html=True,
        )


def _close_share_chart(summary: dict[str, Any]) -> go.Figure:
    fig = go.Figure()
    bands = (
        ("Within 0.25 s per lap", "within_0_25_share", "#B138DD"),
        ("0.25–0.5 s per lap", "between_0_25_and_0_5", "#00D26A"),
        ("0.5–1.0 s per lap", "between_0_5_and_1_0", "#FFD12E"),
        ("More than 1.0 s per lap", "over_1_0", "#FF1E1E"),
    )
    models = list(MODEL_SPECS)
    for label, key, color in bands:
        x_values = []
        y_values = []
        for slug, name, _, _ in models:
            stats = summary["models"][slug]
            if key == "within_0_25_share":
                value = stats["within_0_25_share"]
            elif key == "between_0_25_and_0_5":
                value = stats["within_0_5_share"] - stats["within_0_25_share"]
            elif key == "between_0_5_and_1_0":
                value = stats["within_1_0_share"] - stats["within_0_5_share"]
            else:
                value = 1.0 - stats["within_1_0_share"]
            x_values.append(max(0.0, value) * 100)
            y_values.append(name)
        fig.add_trace(
            go.Bar(
                x=x_values,
                y=y_values,
                name=label,
                orientation="h",
                marker_color=color,
                hovertemplate="%{y}<br>%{x:.1f}%<extra>" + label + "</extra>",
            )
        )
    fig.update_layout(
        barmode="stack",
        height=460,
        margin={"l": 8, "r": 8, "t": 10, "b": 25},
        paper_bgcolor="#1A1A22",
        plot_bgcolor="#1A1A22",
        font={"color": "#F2F2F2"},
        xaxis={"title": "Share of stops (%)", "range": [0, 100], "gridcolor": "#34343F"},
        yaxis={"autorange": "reversed", "gridcolor": "#34343F"},
        legend={"orientation": "h", "y": -0.15},
    )
    return fig


def render_season_results() -> None:
    data = load_app_data()
    page_heading(
        "SEASON RESULTS",
        "Compare the saved seasons",
        "The 2024 season helped choose the models. The 2025 and 2026 seasons were each tested once.",
    )
    season = st.selectbox(
        "Season",
        ["2024", "2025", "2026"],
        index=2,
        key="results_season",
        format_func=lambda value: SEASON_LABELS[value],
    )
    summary = data["summary"]["seasons"][season]
    heading_with_help("Average miss by model", "MAE")
    st.caption(f"{summary['n_stops']} evaluated stops · {summary['n_races_with_evaluated_stops']} races with evaluated stops")
    _timing_tower_by_mae(summary)
    technical_help("baseline")
    st.caption("B1 is the baseline: it always guesses the usual gain learned before the test season.")

    st.markdown("---")
    st.subheader("How often was each model close?")
    st.plotly_chart(
        _close_share_chart(summary),
        use_container_width=True,
        config={"displayModeBar": False},
    )
    st.caption(
        "The bars divide stops by how far each model's guess was from what happened."
    )

    st.markdown("---")
    st.subheader("Average miss by race")
    season_stops = data["stops"].loc[data["stops"]["season"].astype(str).eq(season)]
    grouped = (
        season_stops.groupby(["race_id", "race_name"], as_index=False)[
            [
                "abs_error_huber_ridge_s_per_lap",
                "abs_error_b1_s_per_lap",
            ]
        ]
        .mean()
        .melt(
            id_vars=["race_id", "race_name"],
            var_name="model",
            value_name="average_miss",
        )
    )
    grouped["model"] = grouped["model"].map(
        {
            "abs_error_huber_ridge_s_per_lap": "Huber ridge",
            "abs_error_b1_s_per_lap": "B1 baseline",
        }
    )
    fig = px.bar(
        grouped,
        x="average_miss",
        y="race_name",
        color="model",
        barmode="group",
        orientation="h",
        color_discrete_map={"Huber ridge": "#FF1E1E", "B1 baseline": "#8A8A99"},
        labels={"average_miss": "Average miss (s per lap)", "race_name": "Race"},
    )
    fig.update_layout(
        height=max(420, len(grouped["race_name"].unique()) * 27),
        margin={"l": 8, "r": 8, "t": 10, "b": 25},
        paper_bgcolor="#1A1A22",
        plot_bgcolor="#1A1A22",
        font={"color": "#F2F2F2"},
        xaxis={"gridcolor": "#34343F"},
        yaxis={"autorange": "reversed", "gridcolor": "#34343F"},
        legend={"orientation": "h", "y": -0.12},
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})
    st.caption("Each bar is the average absolute miss across stops in that race.")
    if season == "2026" and summary.get("races_without_evaluated_stops"):
        st.caption("Las Vegas had no eligible stops because of safety cars.")
    page_footer()


def _feature_name(name: str) -> str:
    if name.endswith("__missing"):
        base = name.removesuffix("__missing")
        return f"{FEATURE_LABELS.get(base, base)} was missing"
    return FEATURE_LABELS.get(name, name.replace("_", " ").capitalize())


def render_what_if() -> None:
    data = load_app_data()
    page_heading(
        "TRY IT YOURSELF",
        "Change a few facts",
        "The frozen model reacts to a made-up change. No saved result is altered.",
    )
    technical_help("Huber ridge")
    technical_help("compound")
    stops = data["stops"].loc[data["stops"]["season"].astype(str).eq("2026")].copy()
    features = load_what_if_features().set_index("event_id", drop=False)
    spot_on = next(
        item for item in data["featured"]["2026"] if item["key"] == "spot_on"
    )
    event_ids = stops["event_id"].astype(str).tolist()
    default_id = spot_on["event_id"]
    if default_id not in event_ids:
        default_id = spot_on["event_id"]
    stop_lookup = stops.set_index("event_id")
    selected_id = st.selectbox(
        "2026 stop",
        event_ids,
        index=event_ids.index(default_id),
        key="what_if_event",
        format_func=lambda value: (
            f"{stop_lookup.loc[value, 'race_name']} · "
            f"{stop_lookup.loc[value, 'driver_code']} · lap "
            f"{int(stop_lookup.loc[value, 'pit_in_lap'])}"
        ),
    )
    stop = stops.set_index("event_id").loc[selected_id]
    real_features = features.loc[[selected_id]].drop(columns=["event_id"])
    real_values = at_real_values(real_features)
    model = load_frozen_huber_model()
    original_prediction, _ = predict_with_contributions(model, real_features)
    committed_prediction = float(stop["pred_huber_ridge_s_per_lap"])
    if abs(original_prediction - committed_prediction) >= 1e-9:
        raise ValueError(f"Frozen model did not reproduce the saved stop {selected_id}")

    st.markdown(
        f'<div class="panel"><b>{html.escape(str(stop["race_name"]))}</b> · '
        f'{html.escape(str(stop["driver_code"]))} · pit-in lap '
        f'{int(stop["pit_in_lap"])}<br>Saved guess: '
        f'{html.escape(_format_delta(original_prediction))}</div>',
        unsafe_allow_html=True,
    )
    old_age = st.slider(
        "Old tyre age (laps)",
        min_value=max(0, int(real_values["old_tyre_age"]) - 20),
        max_value=int(real_values["old_tyre_age"]) + 20,
        value=int(real_values["old_tyre_age"]),
        step=1,
        key="what_if_old_age",
    )
    new_compound = st.selectbox(
        "New tyre compound",
        ["SOFT", "MEDIUM", "HARD"],
        index=["SOFT", "MEDIUM", "HARD"].index(str(real_values["new_compound"])),
        key="what_if_compound",
    )
    track_temp = real_values["track_temp"]
    if track_temp is None:
        st.caption("Track temperature was not recorded for this stop; it stays unchanged.")
    else:
        track_temp = st.slider(
            "Track temperature (°C)",
            min_value=float(track_temp - 10),
            max_value=float(track_temp + 10),
            value=float(track_temp),
            step=0.5,
            key="what_if_track_temp",
        )
    changed_features = apply_what_if_changes(
        real_features,
        old_tyre_age=old_age,
        new_compound=str(new_compound),
        track_temp=track_temp,
    )
    changed_prediction, contributions = predict_with_contributions(model, changed_features)
    output_columns = st.columns(2)
    with output_columns[0]:
        st.metric("Saved guess", f"{original_prediction:+.2f} s per lap")
    with output_columns[1]:
        st.metric(
            "Guess with these changes",
            f"{changed_prediction:+.2f} s per lap",
            delta=f"{changed_prediction - original_prediction:+.2f} s per lap",
        )
    st.markdown(
        '<div class="plain-callout">This is the real frozen model reacting to a made-up '
        'change. It does not change any result.</div>',
        unsafe_allow_html=True,
    )
    st.subheader("Five biggest feature contributions")
    contributions["plain_name"] = contributions["feature"].map(_feature_name)
    chart = px.bar(
        contributions,
        x="contribution_s_per_lap",
        y="plain_name",
        orientation="h",
        color="contribution_s_per_lap",
        color_continuous_scale=["#38B6FF", "#8A8A99", "#FF1E1E"],
        labels={
            "contribution_s_per_lap": "Contribution (s per lap)",
            "plain_name": "Feature",
        },
    )
    chart.update_layout(
        height=320,
        margin={"l": 8, "r": 8, "t": 8, "b": 20},
        paper_bgcolor="#1A1A22",
        plot_bgcolor="#1A1A22",
        font={"color": "#F2F2F2"},
        xaxis={"gridcolor": "#34343F"},
        yaxis={"autorange": "reversed", "gridcolor": "#34343F"},
        coloraxis_showscale=False,
    )
    st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})
    st.caption("Each bar is the saved model weight times the scaled feature value.")
    page_footer()


def render_how_we_know() -> None:
    page_heading(
        "HOW WE KNOW",
        "A test, like a race weekend",
        "Each season had a set job. The later test seasons stayed out of model choices.",
    )
    timeline = (
        ("Practice", "Train on 2023.", "model-v1"),
        ("Qualifying", "Choose models on 2024.", "model-v1.1"),
        ("Parc fermé", "Freeze and hash model-v1.1.", "model-v1.1"),
        ("Race 1", "Score 2025 once.", "backtest-2025"),
        ("Parc fermé", "Train the final set on 2023–2025.", "model-v2"),
        ("Race 2", "Score 2026 once under new car rules.", "final-2026"),
    )
    for start in range(0, len(timeline), 3):
        row = st.columns(3)
        for column, (title, description, tag) in zip(row, timeline[start : start + 3]):
            url = f"https://github.com/Sanjai-Quest/Rebound_F1/tree/{tag}"
            with column:
                st.markdown(
                    f'<div class="timeline-card"><strong>{html.escape(title)}</strong>'
                    f'<div>{html.escape(description)}</div><p><a href="{url}" target="_blank">'
                    f'{html.escape(tag)}</a></p></div>',
                    unsafe_allow_html=True,
                )
    st.markdown("")
    st.markdown(
        """
        - The rules were written before each test season.
        - Predictions were committed before their scores were calculated.
        - A second scoring run is refused once the prediction file exists.
        """
    )
    technical_help("baseline")
    st.caption("B1 is the simple reference: always guess the usual gain.")
    page_footer()


def render_why_lstm() -> None:
    data = load_app_data()
    evidence = data["summary"]["sequence_model_evidence_2025"]
    page_heading(
        "MODEL EXPLANATION",
        "Why the LSTM lost",
        "The plot shows the spread of actual changes and model guesses in both test seasons.",
    )
    technical_help("LSTM")
    stops = data["stops"].loc[data["stops"]["season"].astype(str).isin(["2025", "2026"])]
    series = []
    for season in ("2025", "2026"):
        part = stops.loc[stops["season"].astype(str).eq(season)]
        for slug, name in (
            ("actual", "Actual"),
            ("huber_ridge", "Huber ridge"),
            ("lstm_v4", "LSTM V4"),
        ):
            column = (
                "actual_s_per_lap"
                if slug == "actual"
                else f"pred_{slug}_s_per_lap"
            )
            for value in part[column].to_numpy(dtype=float):
                series.append(
                    {
                        "group": f"{season} · {name}",
                        "series": name,
                        "season": season,
                        "change": value,
                    }
                )
    chart_data = pd.DataFrame(series)
    chart = px.box(
        chart_data,
        x="group",
        y="change",
        color="series",
        points=False,
        color_discrete_map={
            "Actual": "#F2F2F2",
            "Huber ridge": "#FF1E1E",
            "LSTM V4": "#B138DD",
        },
        category_orders={
            "group": [
                "2025 · Actual",
                "2025 · Huber ridge",
                "2025 · LSTM V4",
                "2026 · Actual",
                "2026 · Huber ridge",
                "2026 · LSTM V4",
            ]
        },
        labels={"change": "Pace change (s per lap)", "group": "Season and values"},
    )
    chart.update_layout(
        height=430,
        margin={"l": 8, "r": 8, "t": 12, "b": 40},
        paper_bgcolor="#1A1A22",
        plot_bgcolor="#1A1A22",
        font={"color": "#F2F2F2"},
        xaxis={"gridcolor": "#34343F"},
        yaxis={"gridcolor": "#34343F"},
        legend={"orientation": "h", "y": -0.22},
    )
    st.plotly_chart(chart, use_container_width=True, config={"displayModeBar": False})
    st.caption(
        "Each box shows the middle half of values and the line inside marks the median. "
        "All values come from the committed prediction files."
    )

    sequence = evidence["sequence_models_2025"]
    e2_sd = sequence["E2 event LSTM"]["prediction_sd_s_per_lap"]
    rnn_sd = sequence["RNN V4 rollout"]["prediction_sd_s_per_lap"]
    lstm_sd = sequence["LSTM V4 rollout"]["prediction_sd_s_per_lap"]
    actual_sd = evidence["actual_sd_s_per_lap"]
    st.markdown(
        f"The sequence models mostly guessed near the usual gain: their 2025 prediction "
        f"spread was {e2_sd:.3f}, {rnn_sd:.3f} and {lstm_sd:.3f} s per lap, against "
        f"{actual_sd:.3f} s per lap for actual stops."
    )
    correlations = [
        sequence["E2 event LSTM"]["pearson_r"],
        sequence["RNN V4 rollout"]["pearson_r"],
        sequence["LSTM V4 rollout"]["pearson_r"],
    ]
    huber_r = evidence["huber_ridge"]["pearson_r"]
    st.markdown(
        f"Their small changes followed actual values weakly (correlations "
        f"{correlations[0]:.2f}, {correlations[1]:.2f} and {correlations[2]:.2f}); "
        f"Huber ridge was {huber_r:.2f}."
    )
    curve = evidence["learning_curve"]
    h, m, e, r = (
        curve["huber_ridge_mae_75_to_100_s_per_lap"],
        curve["mlp_mae_75_to_100_s_per_lap"],
        curve["e2_mae_75_to_100_s_per_lap"],
        curve["rnn_v4_mae_75_to_100_s_per_lap"],
    )
    st.markdown(
        f"From 75% to all training races, Huber ridge ({h[0]:.3f} to {h[1]:.3f}) "
        f"and MLP ({m[0]:.3f} to {m[1]:.3f}) improved, while E2 "
        f"({e[0]:.3f} to {e[1]:.3f}) and RNN V4 ({r[0]:.3f} to {r[1]:.3f}) "
        "stayed near 0.62 s per lap."
    )
    page_footer()

