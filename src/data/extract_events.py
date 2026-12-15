"""Pit-stop event extraction and target construction for REBOUND Phase 05.

Detects candidate pit-stop and stint transitions per (season, race, driver),
verifies genuine dry-weather tyre replacements, separates prediction
eligibility (known at end of out-lap) from target evaluability (subsequent two
laps) to prevent future-selection bias, computes `target_pace_delta`, and
outputs processed event and provenance tables under `data/processed/`.

The 2026 holdout is processed only with explicit authorization.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.clean import classify_track_status_issue


HOLDOUT_SEASONS: frozenset[str] = frozenset({"2026"})
DRY_COMPOUNDS: frozenset[str] = frozenset({"SOFT", "MEDIUM", "HARD"})
WET_COMPOUNDS: frozenset[str] = frozenset({"INTERMEDIATE", "WET"})

EVENT_COLUMNS: tuple[str, ...] = (
    # Event & entity identifiers
    "event_id",
    "season",
    "race_id",
    "race_name",
    "driver_id",
    "team",
    # Known at or before prediction timestamp (end of out-lap)
    "old_stint_number",
    "new_stint_number",
    "pit_in_lap",
    "pit_out_lap",
    "prediction_timestamp",
    "prediction_session_time",
    "old_compound",
    "new_compound",
    "old_tyre_age",
    "replacement_tyre_age",
    "same_compound",
    "new_tyre_fresh",
    "previous_lap_1",
    "previous_lap_2",
    "previous_lap_3",
    "previous_mean_pace",
    "gap_ahead_at_outlap_s",
    "stint_best_clean_lap",
    "stint_loss_s",
    "old_stint_clean_laps",
    "race_ctx_n",
    "race_ctx_median_delta",
    "pit_window_yellow",
    # Future outcome & target columns (strictly separated from model inputs)
    "future_lap_1",
    "future_lap_2",
    "future_mean_pace",
    "target_pace_delta",
    # Eligibility, evaluability & rejection classification
    "prediction_eligible",
    "target_evaluable",
    "rejection_reason",
)

PROVENANCE_COLUMNS: tuple[str, ...] = (
    "event_id",
    "season",
    "race_id",
    "driver_id",
    "verified_tyre_replacement",
    "prediction_eligible",
    "target_evaluable",
    "rejection_reason",
    "previous_lap_1_number",
    "previous_lap_2_number",
    "previous_lap_3_number",
    "pit_in_lap_number",
    "pit_out_lap_number",
    "future_lap_1_number",
    "future_lap_2_number",
    "pre_window_track_statuses",
    "pit_window_track_statuses",
    "future_window_track_statuses",
    "lap_source_format",
    "lap_source_file",
)


def _is_present(value: Any) -> bool:
    return value is not None and not pd.isna(value)


def _as_int_or_none(value: Any) -> int | None:
    if not _is_present(value):
        return None
    return int(value)


def _as_float_or_none(value: Any) -> float | None:
    if not _is_present(value):
        return None
    val = float(value)
    return val if np.isfinite(val) else None


def _as_bool_or_none(value: Any) -> bool | None:
    if not _is_present(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    return None


def _as_str_or_none(value: Any) -> str | None:
    if not _is_present(value):
        return None
    text = str(value).strip()
    return None if text in ("", "None", "nan", "<NA>") else text


def compute_outlap_end_utc(out_row: dict[str, Any]) -> str | None:
    """Compute exact UTC ISO timestamp at end of the out-lap (`lSD + (sesT - lST)`)."""
    start_utc = _as_str_or_none(out_row.get("lap_start_utc"))
    l_start = _as_float_or_none(out_row.get("lap_start_time"))
    l_end = _as_float_or_none(out_row.get("lap_end_time"))
    if start_utc is None or l_start is None or l_end is None:
        return None
    dt_start = datetime.fromisoformat(start_utc.replace("Z", "+00:00"))
    if dt_start.tzinfo is None:
        dt_start = dt_start.replace(tzinfo=timezone.utc)
    dt_end = dt_start + timedelta(seconds=(l_end - l_start))
    return dt_end.isoformat().replace("+00:00", "Z")


def _build_event_id(
    season: int,
    race_id: str,
    driver_id: str,
    pit_in_lap: int | None,
    pit_out_lap: int | None,
) -> str:
    race_slug = race_id.removeprefix(f"{season}_")
    in_tok = str(pit_in_lap) if pit_in_lap is not None else "none"
    out_tok = str(pit_out_lap) if pit_out_lap is not None else "none"
    return f"{season}_{race_slug}_{driver_id}_pit_{in_tok}_{out_tok}"


def _detect_candidate_indices(rows: list[dict[str, Any]]) -> list[tuple[int | None, int | None, str]]:
    """Identify candidate (in_idx, out_idx, detection_kind) transitions for one driver stint history."""
    candidates: list[tuple[int | None, int | None, str]] = []
    matched_in: set[int] = set()
    matched_out: set[int] = set()

    # Pass 1: consecutive pit_in -> pit_out transitions (standard pit stops).
    for idx in range(1, len(rows)):
        prev_row = rows[idx - 1]
        curr_row = rows[idx]
        prev_lap = _as_int_or_none(prev_row.get("lap_number"))
        curr_lap = _as_int_or_none(curr_row.get("lap_number"))
        prev_pin = _as_float_or_none(prev_row.get("pit_in_time"))
        curr_pout = _as_float_or_none(curr_row.get("pit_out_time"))
        prev_stint = _as_int_or_none(prev_row.get("stint_number"))
        curr_stint = _as_int_or_none(curr_row.get("stint_number"))
        stint_changed = (
            prev_stint is not None and curr_stint is not None and curr_stint != prev_stint
        )

        consecutive = prev_lap is not None and curr_lap is not None and curr_lap == prev_lap + 1
        if consecutive and prev_pin is not None and curr_pout is not None:
            candidates.append((idx - 1, idx, "pin_pout_pair"))
            matched_in.add(idx - 1)
            matched_out.add(idx)
        elif consecutive and stint_changed:
            candidates.append((idx - 1, idx, "stint_transition_without_full_markers"))
            matched_in.add(idx - 1)
            matched_out.add(idx)

    # Pass 2: unmatched pit_out_time (e.g. Lap 1 pit-lane start or missing pit_in).
    for idx, row in enumerate(rows):
        if idx in matched_out:
            continue
        if _as_float_or_none(row.get("pit_out_time")) is not None:
            lap_num = _as_int_or_none(row.get("lap_number"))
            kind = "pit_lane_start_lap_1" if lap_num == 1 else "unmatched_pit_out"
            candidates.append((None, idx, kind))

    # Pass 3: unmatched pit_in_time (e.g. retired in pit lane).
    for idx, row in enumerate(rows):
        if idx in matched_in:
            continue
        if _as_float_or_none(row.get("pit_in_time")) is not None:
            candidates.append((idx, None, "unmatched_pit_in"))

    candidates.sort(key=lambda item: (item[1] if item[1] is not None else item[0] or 0))
    return candidates


def _evaluate_candidate_event(
    rows: list[dict[str, Any]],
    lap_to_idx: dict[int, int],
    in_idx: int | None,
    out_idx: int | None,
    detection_kind: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate one candidate pit event and build both event and provenance records."""
    ref_row = rows[out_idx] if out_idx is not None else rows[in_idx]  # type: ignore[index]
    season = int(ref_row["season"])
    race_id = str(ref_row["race_id"])
    race_name = str(ref_row["race_name"])
    driver_id = str(ref_row["driver_id"])
    team = _as_str_or_none(ref_row.get("team")) or ""
    source_format = str(ref_row.get("source_format", ""))
    source_file = str(ref_row.get("source_file", ""))

    in_row = rows[in_idx] if in_idx is not None else None
    out_row = rows[out_idx] if out_idx is not None else None

    pit_in_lap = _as_int_or_none(in_row.get("lap_number")) if in_row else None
    pit_out_lap = _as_int_or_none(out_row.get("lap_number")) if out_row else None
    old_stint = _as_int_or_none(in_row.get("stint_number")) if in_row else None
    new_stint = _as_int_or_none(out_row.get("stint_number")) if out_row else None
    old_compound = _as_str_or_none(in_row.get("tyre_compound")) if in_row else None
    new_compound = _as_str_or_none(out_row.get("tyre_compound")) if out_row else None
    old_age = _as_int_or_none(in_row.get("tyre_age_laps")) if in_row else None
    new_age = _as_int_or_none(out_row.get("tyre_age_laps")) if out_row else None
    fresh_out = _as_bool_or_none(out_row.get("fresh_tyre")) if out_row else None
    pred_ts_utc = compute_outlap_end_utc(out_row) if out_row else None
    pred_ses_t = _as_float_or_none(out_row.get("lap_end_time")) if out_row else None

    event_id = _build_event_id(season, race_id, driver_id, pit_in_lap, pit_out_lap)
    same_compound = (
        (old_compound == new_compound)
        if (old_compound is not None and new_compound is not None)
        else None
    )

    # Pre-pit and future window indices (strictly consecutive lap numbers).
    pre_rows: list[dict[str, Any] | None] = []
    if pit_in_lap is not None:
        pre_rows = [
            rows[lap_to_idx[n]] if n in lap_to_idx else None
            for n in (pit_in_lap - 3, pit_in_lap - 2, pit_in_lap - 1)
        ]
    else:
        pre_rows = [None, None, None]

    fut_rows: list[dict[str, Any] | None] = []
    if pit_out_lap is not None:
        fut_rows = [
            rows[lap_to_idx[n]] if n in lap_to_idx else None
            for n in (pit_out_lap + 1, pit_out_lap + 2)
        ]
    else:
        fut_rows = [None, None]

    prev_lap_times = [
        _as_float_or_none(r.get("lap_time_seconds")) if r else None for r in pre_rows
    ]
    fut_lap_times = [
        _as_float_or_none(r.get("lap_time_seconds")) if r else None for r in fut_rows
    ]
    old_stint_clean_laps = [
        row
        for row in rows
        if pit_in_lap is not None
        and _as_int_or_none(row.get("lap_number")) is not None
        and _as_int_or_none(row.get("lap_number")) < pit_in_lap
        and _as_int_or_none(row.get("stint_number")) == old_stint
        and _as_bool_or_none(row.get("is_clean_racing_lap")) is True
    ]
    clean_old_stint_times = [
        lap_time
        for row in old_stint_clean_laps
        if (lap_time := _as_float_or_none(row.get("lap_time_seconds"))) is not None
    ]
    stint_best_clean_lap = min(clean_old_stint_times) if clean_old_stint_times else None

    # --- Step A: Prediction eligibility (ONLY information at or before prediction_timestamp) ---
    verified_tyre_change = False
    rejection_reason = _check_prediction_eligibility(
        detection_kind=detection_kind,
        in_row=in_row,
        out_row=out_row,
        old_stint=old_stint,
        new_stint=new_stint,
        old_compound=old_compound,
        new_compound=new_compound,
        old_age=old_age,
        new_age=new_age,
        fresh_out=fresh_out,
        pre_rows=pre_rows,
    )

    if rejection_reason is None:
        verified_tyre_change = True
        prediction_eligible = True
        prev_mean_pace = float(np.mean(prev_lap_times))  # type: ignore[arg-type]
    else:
        # Still record whether a genuine tyre swap happened when structural markers exist.
        verified_tyre_change = _is_verified_tyre_swap(
            detection_kind, old_stint, new_stint, old_compound, new_compound, old_age, new_age, fresh_out
        )
        prediction_eligible = False
        prev_mean_pace = (
            float(np.mean(prev_lap_times))
            if all(t is not None and t > 0 for t in prev_lap_times)
            else None
        )

    # --- Step B: Target evaluability (strictly separated to prevent future-selection bias) ---
    target_evaluable = False
    fut_mean_pace: float | None = None
    target_delta: float | None = None
    final_reason = rejection_reason or ""

    if prediction_eligible:
        target_issue = _check_target_evaluability(fut_rows=fut_rows, new_stint=new_stint)
        if target_issue is None:
            target_evaluable = True
            fut_mean_pace = float(np.mean(fut_lap_times))  # type: ignore[arg-type]
            target_delta = fut_mean_pace - prev_mean_pace  # type: ignore[operator]
        else:
            final_reason = target_issue

    event_record = {
        "event_id": event_id,
        "season": season,
        "race_id": race_id,
        "race_name": race_name,
        "driver_id": driver_id,
        "team": team,
        "old_stint_number": old_stint,
        "new_stint_number": new_stint,
        "pit_in_lap": pit_in_lap,
        "pit_out_lap": pit_out_lap,
        "prediction_timestamp": pred_ts_utc,
        "prediction_session_time": pred_ses_t,
        "old_compound": old_compound,
        "new_compound": new_compound,
        "old_tyre_age": old_age,
        "replacement_tyre_age": new_age,
        "same_compound": same_compound,
        "new_tyre_fresh": fresh_out,
        "previous_lap_1": prev_lap_times[0],
        "previous_lap_2": prev_lap_times[1],
        "previous_lap_3": prev_lap_times[2],
        "previous_mean_pace": prev_mean_pace,
        "gap_ahead_at_outlap_s": (
            _as_float_or_none(out_row.get("gap_ahead_on_track_s")) if out_row else None
        ),
        "stint_best_clean_lap": stint_best_clean_lap,
        "stint_loss_s": (
            prev_mean_pace - stint_best_clean_lap
            if prev_mean_pace is not None and stint_best_clean_lap is not None
            else None
        ),
        "old_stint_clean_laps": len(old_stint_clean_laps),
        "race_ctx_n": 0,
        "race_ctx_median_delta": None,
        "pit_window_yellow": any(
            _as_bool_or_none(row.get("has_yellow")) is True
            for row in (in_row, out_row)
            if row is not None
        ),
        "_future_lap_2_end_time": (
            _as_float_or_none(fut_rows[1].get("lap_end_time")) if fut_rows[1] else None
        ),
        "future_lap_1": fut_lap_times[0],
        "future_lap_2": fut_lap_times[1],
        "future_mean_pace": fut_mean_pace,
        "target_pace_delta": target_delta,
        "prediction_eligible": prediction_eligible,
        "target_evaluable": target_evaluable,
        "rejection_reason": final_reason,
    }

    provenance_record = {
        "event_id": event_id,
        "season": season,
        "race_id": race_id,
        "driver_id": driver_id,
        "verified_tyre_replacement": verified_tyre_change,
        "prediction_eligible": prediction_eligible,
        "target_evaluable": target_evaluable,
        "rejection_reason": final_reason,
        "previous_lap_1_number": _as_int_or_none(pre_rows[0].get("lap_number")) if pre_rows[0] else None,
        "previous_lap_2_number": _as_int_or_none(pre_rows[1].get("lap_number")) if pre_rows[1] else None,
        "previous_lap_3_number": _as_int_or_none(pre_rows[2].get("lap_number")) if pre_rows[2] else None,
        "pit_in_lap_number": pit_in_lap,
        "pit_out_lap_number": pit_out_lap,
        "future_lap_1_number": _as_int_or_none(fut_rows[0].get("lap_number")) if fut_rows[0] else None,
        "future_lap_2_number": _as_int_or_none(fut_rows[1].get("lap_number")) if fut_rows[1] else None,
        "pre_window_track_statuses": "|".join(
            (_as_str_or_none(r.get("track_status")) or "NA") if r else "MISSING" for r in pre_rows
        ),
        "pit_window_track_statuses": "|".join(
            (_as_str_or_none(r.get("track_status")) or "NA") if r else "MISSING"
            for r in (in_row, out_row)
        ),
        "future_window_track_statuses": "|".join(
            (_as_str_or_none(r.get("track_status")) or "NA") if r else "MISSING" for r in fut_rows
        ),
        "lap_source_format": source_format,
        "lap_source_file": source_file,
    }
    return event_record, provenance_record


def _is_verified_tyre_swap(
    detection_kind: str,
    old_stint: int | None,
    new_stint: int | None,
    old_compound: str | None,
    new_compound: str | None,
    old_age: int | None,
    new_age: int | None,
    fresh_out: bool | None,
) -> bool:
    if detection_kind != "pin_pout_pair":
        return False
    if old_stint is None or new_stint is None or new_stint != old_stint + 1:
        return False
    if old_compound is None or new_compound is None or old_age is None or new_age is None:
        return False
    if new_compound != old_compound:
        return True
    if fresh_out is True:
        return True
    return new_age != old_age + 1


def _rainfall_window_issue(
    rows: list[dict[str, Any] | None],
    prefix: str = "",
) -> str | None:
    for row in rows:
        if row is None:
            continue
        rainfall = _as_bool_or_none(row.get("rainfall_asof"))
        if rainfall is None:
            return f"{prefix}rainfall_unknown"
        if rainfall:
            return f"{prefix}wet_weather"
    return None


def _canonical_lap_timing_issue(row: dict[str, Any], prefix: str) -> str | None:
    if _as_bool_or_none(row.get("is_clean_racing_lap")) is True:
        return None
    reason = _as_str_or_none(row.get("clean_fail_reason")) or "unclean_lap"
    if reason == "fastf1_generated":
        reason = "fastf1_generated_lap"
    label = "invalid_pre_pit_timing" if prefix == "pre_pit" else f"{prefix}invalid_timing"
    return f"{label}:{reason}"


def _race_context_values(
    event: dict[str, Any],
    all_events: list[dict[str, Any]],
) -> tuple[int, float | None]:
    prediction_time = _as_float_or_none(event.get("prediction_session_time"))
    if prediction_time is None:
        return 0, None
    prior_deltas = [
        delta
        for other in all_events
        if other.get("event_id") != event.get("event_id")
        and other.get("season") == event.get("season")
        and other.get("race_id") == event.get("race_id")
        and _as_bool_or_none(other.get("target_evaluable")) is True
        and (future_end := _as_float_or_none(other.get("_future_lap_2_end_time"))) is not None
        and future_end < prediction_time
        and (delta := _as_float_or_none(other.get("target_pace_delta"))) is not None
    ]
    return len(prior_deltas), float(np.median(prior_deltas)) if prior_deltas else None


def _attach_race_context(events: list[dict[str, Any]]) -> None:
    for event in events:
        event["race_ctx_n"], event["race_ctx_median_delta"] = _race_context_values(event, events)


def _check_prediction_eligibility(
    detection_kind: str,
    in_row: dict[str, Any] | None,
    out_row: dict[str, Any] | None,
    old_stint: int | None,
    new_stint: int | None,
    old_compound: str | None,
    new_compound: str | None,
    old_age: int | None,
    new_age: int | None,
    fresh_out: bool | None,
    pre_rows: list[dict[str, Any] | None],
) -> str | None:
    """Validate all pre-cutoff and at-out-lap rules without touching future laps."""
    if detection_kind == "pit_lane_start_lap_1":
        return "pit_lane_start_lap_1"
    if detection_kind == "unmatched_pit_in":
        return "retired_in_pits_or_missing_outlap"
    if detection_kind == "unmatched_pit_out":
        return "missing_pit_in_marker"
    if detection_kind != "pin_pout_pair" or in_row is None or out_row is None:
        return "ambiguous_stint_boundary"

    if old_stint is None or new_stint is None or new_stint != old_stint + 1:
        return "incorrect_stint_progression"

    if old_compound is None or new_compound is None or old_age is None or new_age is None:
        return "missing_tyre_metadata"

    if not _is_verified_tyre_swap(
        detection_kind, old_stint, new_stint, old_compound, new_compound, old_age, new_age, fresh_out
    ):
        return "unverified_tyre_change"

    # Wet-weather compound and rainfall checks up to out-lap.
    if old_compound in WET_COMPOUNDS or new_compound in WET_COMPOUNDS:
        return "wet_weather_compound"
    if old_compound not in DRY_COMPOUNDS or new_compound not in DRY_COMPOUNDS:
        return "unknown_tyre_compound"

    if any(r is None for r in pre_rows):
        return "missing_pre_pit_lap"

    pre_valid_rows: list[dict[str, Any]] = [r for r in pre_rows if r is not None]

    rainfall_issue = _rainfall_window_issue([*pre_valid_rows, in_row, out_row])
    if rainfall_issue is not None:
        return rainfall_issue

    # Check another pit stop inside pre-pit window or double-pit on in/out lap.
    if any(
        _as_float_or_none(r.get("pit_in_time")) is not None
        or _as_float_or_none(r.get("pit_out_time")) is not None
        for r in pre_valid_rows
    ):
        return "pit_stop_in_pre_window"
    if _as_float_or_none(in_row.get("pit_out_time")) is not None:
        return "pit_stop_in_pre_window"
    if _as_float_or_none(out_row.get("pit_in_time")) is not None:
        return "pit_stop_on_out_lap"

    # Check consistent pre-pit stint progression and compounds.
    for r in pre_valid_rows:
        if _as_int_or_none(r.get("stint_number")) != old_stint:
            return "ambiguous_stint_boundary"
        if _as_str_or_none(r.get("tyre_compound")) in WET_COMPOUNDS:
            return "wet_weather_compound"

    # A yellow-only pit-in/out-lap cannot affect the target; other non-green
    # statuses in those laps and any pre-pit status remain disqualifying.
    pit_window_rows = []
    for row in (in_row, out_row):
        status = _as_str_or_none(row.get("track_status_raw")) if row else None
        yellow_only = (
            status is not None
            and "2" in status
            and set(status).issubset({"1", "2"})
        )
        if not yellow_only:
            pit_window_rows.append(row)
    status_issue = classify_track_status_issue([*pre_valid_rows, *pit_window_rows])
    if status_issue is not None:
        return status_issue

    # Check valid racing timing on all 3 pre-pit laps.
    for r in pre_valid_rows:
        timing_issue = _canonical_lap_timing_issue(r, "pre_pit")
        if timing_issue is not None:
            return timing_issue

    if _as_float_or_none(out_row.get("lap_end_time")) is None:
        return "missing_prediction_timestamp"

    return None


def _check_target_evaluability(
    fut_rows: list[dict[str, Any] | None],
    new_stint: int | None,
) -> str | None:
    """Validate whether the 2 post-out-lap racing laps form a clean evaluable target."""
    if any(r is None for r in fut_rows):
        return "future_driver_retirement_or_missing_lap"

    fut_valid_rows: list[dict[str, Any]] = [r for r in fut_rows if r is not None]

    if any(
        _as_float_or_none(r.get("pit_in_time")) is not None
        or _as_float_or_none(r.get("pit_out_time")) is not None
        for r in fut_valid_rows
    ):
        return "future_pit_stop_in_window"

    for r in fut_valid_rows:
        if _as_int_or_none(r.get("stint_number")) != new_stint:
            return "future_ambiguous_stint_boundary"

    rainfall_issue = _rainfall_window_issue(fut_valid_rows, prefix="future_")
    if rainfall_issue is not None:
        return rainfall_issue
    if any(_as_str_or_none(r.get("tyre_compound")) in WET_COMPOUNDS for r in fut_valid_rows):
        return "future_wet_weather_compound"

    status_issue = classify_track_status_issue(fut_valid_rows, prefix="future_")
    if status_issue is not None:
        return status_issue

    for r in fut_valid_rows:
        timing_issue = _canonical_lap_timing_issue(r, "future_")
        if timing_issue is not None:
            return timing_issue

    return None


def extract_events_from_dataframe(laps_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract eligible events, rejected events, and provenance from canonical laps."""
    if laps_df.empty:
        return (
            pd.DataFrame(columns=list(EVENT_COLUMNS)),
            pd.DataFrame(columns=list(EVENT_COLUMNS)),
            pd.DataFrame(columns=list(PROVENANCE_COLUMNS)),
        )
    required_columns = {
        "is_clean_racing_lap",
        "clean_fail_reason",
        "track_status_raw",
        "has_sc_or_vsc",
        "has_yellow",
        "has_red",
        "rainfall_asof",
        "gap_ahead_on_track_s",
    }
    missing_columns = required_columns.difference(laps_df.columns)
    if missing_columns:
        raise ValueError(f"Canonical lap table missing required columns: {sorted(missing_columns)}")

    sorted_df = laps_df.sort_values(
        by=["season", "race_id", "driver_id", "lap_number"], kind="mergesort"
    ).reset_index(drop=True)

    event_records: list[dict[str, Any]] = []
    provenance_records: list[dict[str, Any]] = []

    for (_, _, _), group_df in sorted_df.groupby(["season", "race_id", "driver_id"], sort=False):
        rows = group_df.to_dict(orient="records")
        lap_to_idx: dict[int, int] = {}
        for idx, row in enumerate(rows):
            lap_num = _as_int_or_none(row.get("lap_number"))
            if lap_num is not None:
                lap_to_idx[lap_num] = idx

        candidates = _detect_candidate_indices(rows)
        for in_idx, out_idx, detection_kind in candidates:
            event_rec, prov_rec = _evaluate_candidate_event(
                rows, lap_to_idx, in_idx, out_idx, detection_kind
            )
            provenance_records.append(prov_rec)
            event_records.append(event_rec)

    _attach_race_context(event_records)
    eligible_records = [record for record in event_records if record["prediction_eligible"]]
    rejected_records = [record for record in event_records if not record["prediction_eligible"]]
    eligible_df = _coerce_event_dtypes(pd.DataFrame(eligible_records, columns=list(EVENT_COLUMNS)))
    rejected_df = _coerce_event_dtypes(pd.DataFrame(rejected_records, columns=list(EVENT_COLUMNS)))
    provenance_df = pd.DataFrame(provenance_records, columns=list(PROVENANCE_COLUMNS))
    return eligible_df, rejected_df, provenance_df


def _coerce_event_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce consistent numeric, nullable integer, and boolean dtypes."""
    float_cols = (
        "prediction_session_time",
        "previous_lap_1",
        "previous_lap_2",
        "previous_lap_3",
        "previous_mean_pace",
        "gap_ahead_at_outlap_s",
        "stint_best_clean_lap",
        "stint_loss_s",
        "race_ctx_median_delta",
        "future_lap_1",
        "future_lap_2",
        "future_mean_pace",
        "target_pace_delta",
    )
    int_cols = (
        "season",
        "old_stint_number",
        "new_stint_number",
        "pit_in_lap",
        "pit_out_lap",
        "old_tyre_age",
        "replacement_tyre_age",
        "old_stint_clean_laps",
        "race_ctx_n",
    )
    for col in float_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("float64")
    for col in int_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce").astype("Int64")
    for col in (
        "same_compound",
        "new_tyre_fresh",
        "pit_window_yellow",
        "prediction_eligible",
        "target_evaluable",
    ):
        df[col] = df[col].astype("boolean")
    df["rejection_reason"] = df["rejection_reason"].fillna("").astype(str)
    return df


def process_season(
    season: str,
    canonical_dir: Path,
    processed_dir: Path,
    authorize_holdout: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Extract events from canonical laps for one development season."""
    if str(season) in HOLDOUT_SEASONS and not authorize_holdout:
        raise ValueError(f"Holdout season {season} is strictly isolated and forbidden.")

    laps_path = canonical_dir / f"canonical_laps_{season}.csv"
    if not laps_path.exists():
        raise FileNotFoundError(f"Canonical lap table not found: {laps_path}")

    laps_df = pd.read_csv(laps_path, low_memory=False)
    eligible_df, rejected_df, provenance_df = extract_events_from_dataframe(laps_df)

    processed_dir.mkdir(parents=True, exist_ok=True)
    out_path = processed_dir / f"rebound_events_{season}.csv"
    eligible_df.to_csv(out_path, index=False)
    return eligible_df, rejected_df, provenance_df


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 05 event extraction."""
    parser = argparse.ArgumentParser(description="REBOUND pit-stop event extraction from canonical laps.")
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=["2023", "2024", "2025"],
        help="Seasons to process (2023 2024 2025). Holdout 2026 is forbidden.",
    )
    parser.add_argument(
        "--canonical-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory containing canonical_laps_<season>.csv files.",
    )
    parser.add_argument(
        "--processed-dir",
        type=Path,
        default=Path("data/processed"),
        help="Directory for processed output CSV files.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("data/manifests/event_extraction_summary.json"),
        help="Path for structural extraction summary JSON.",
    )
    parser.add_argument("--authorize-holdout", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Execute event extraction across 2023, 2024, and reserved 2025."""
    args = parse_args()
    if any(str(season) in HOLDOUT_SEASONS for season in args.seasons) and not args.authorize_holdout:
        raise ValueError("Season 2026 requires --authorize-holdout.")
    all_rejected: list[pd.DataFrame] = []
    all_provenance: list[pd.DataFrame] = []
    summary: dict[str, Any] = {"seasons": {}}

    for season in args.seasons:
        season_str = str(season)
        eligible_df, rejected_df, provenance_df = process_season(
            season=season_str,
            canonical_dir=args.canonical_dir,
            processed_dir=args.processed_dir,
            authorize_holdout=args.authorize_holdout,
        )
        all_rejected.append(rejected_df)
        all_provenance.append(provenance_df)

        # Keep 2025 outcomes reserved: report only structural file/schema status for 2025.
        if season_str == "2025":
            summary["seasons"][season_str] = {
                "status": "reserved_backtest_generated",
                "output_file": (args.processed_dir / "rebound_events_2025.csv").as_posix(),
                "columns": len(eligible_df.columns),
                "schema_matches": list(eligible_df.columns) == list(EVENT_COLUMNS),
            }
            print(
                f"Season {season_str}: structural generation complete "
                f"(reserved for backtesting; outcomes withheld from development summary)."
            )
        else:
            verified_swaps = int(provenance_df["verified_tyre_replacement"].sum())
            eligible_count = len(eligible_df)
            evaluable_count = int(eligible_df["target_evaluable"].sum())
            rejected_count = len(rejected_df)
            rej_counts = rejected_df["rejection_reason"].value_counts().to_dict()
            fut_rej_counts = (
                eligible_df.loc[~eligible_df["target_evaluable"], "rejection_reason"]
                .value_counts()
                .to_dict()
            )
            summary["seasons"][season_str] = {
                "candidate_pit_events": len(provenance_df),
                "verified_tyre_replacements": verified_swaps,
                "prediction_eligible_events": eligible_count,
                "target_evaluable_events": evaluable_count,
                "prediction_eligible_but_unevaluable": eligible_count - evaluable_count,
                "rejected_pre_cutoff_events": rejected_count,
                "pre_cutoff_rejection_reasons": {str(k): int(v) for k, v in rej_counts.items()},
                "future_unevaluable_reasons": {str(k): int(v) for k, v in fut_rej_counts.items()},
            }
            print(
                f"Season {season_str}: candidates={len(provenance_df)}, "
                f"verified_swaps={verified_swaps}, eligible={eligible_count}, "
                f"evaluable={evaluable_count}, rejected={rejected_count}"
            )

    rejected_all_df = pd.concat(all_rejected, ignore_index=True)
    provenance_all_df = pd.concat(all_provenance, ignore_index=True)

    # Assert unique event identifiers across all extracted events.
    if provenance_all_df["event_id"].duplicated().any():
        dups = provenance_all_df[provenance_all_df["event_id"].duplicated()]["event_id"].tolist()
        raise AssertionError(f"Duplicate event_id values detected: {dups[:5]}")

    if "2026" in [str(season) for season in args.seasons]:
        rejected_name = "rejected_events_2026.csv"
        provenance_name = "event_provenance_2026.csv"
        summary_out = args.summary_out.with_name(
            f"{args.summary_out.stem}_2026{args.summary_out.suffix}"
        )
    else:
        rejected_name = "rejected_events.csv"
        provenance_name = "event_provenance.csv"
        summary_out = args.summary_out
    rejected_all_df.to_csv(args.processed_dir / rejected_name, index=False)
    provenance_all_df.to_csv(args.processed_dir / provenance_name, index=False)

    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {rejected_name}, {provenance_name}, and {summary_out}")


if __name__ == "__main__":
    main()
