"""Build leak-free event, sequence, and rebound-rollout datasets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
CONFIG_DIR = ROOT / "configs"
SEASONS = ("2023", "2024", "2025")
COMPOUND_ORD = {"SOFT": 0.0, "MEDIUM": 1.0, "HARD": 2.0}
MANDATED_LIMITS = {
    "2023_qatar_grand_prix": 18,
    "2025_qatar_grand_prix": 25,
    "2026_qatar_grand_prix": 27,
}
PIPELINE_SEASONS = (*SEASONS, "2026")

EVENT_METADATA_COLUMNS = (
    "event_id",
    "season",
    "race_id",
    "circuit_id",
    "driver_id",
    "team",
    "transition",
    "mandated_stint_limit_laps",
)
EVENT_FEATURE_COLUMNS = (
    "old_compound_ord",
    "new_compound_ord",
    "compound_step",
    "old_is_soft",
    "old_is_medium",
    "old_is_hard",
    "new_is_soft",
    "new_is_medium",
    "new_is_hard",
    "old_tyre_age",
    "replacement_tyre_age",
    "new_tyre_fresh",
    "same_compound",
    "previous_lap_1",
    "previous_lap_2",
    "previous_lap_3",
    "previous_mean_pace",
    "previous_std",
    "previous_slope",
    "old_stint_clean_laps",
    "stint_best_clean_lap",
    "stint_loss_s",
    "old_stint_deg_slope_s_per_lap",
    "pit_lane_time_s",
    "out_lap_time_s",
    "out_lap_vs_prev_mean_s",
    "pit_window_yellow",
    "pit_in_lap",
    "position_at_outlap",
    "gap_ahead_at_outlap_s",
    "race_ctx_n",
    "race_ctx_median_delta",
    "circuit_prior_n",
    "circuit_prior_median_delta",
    "track_temp",
    "air_temp",
    "humidity",
    "track_temp_change_5",
)
EVENT_TARGET_COLUMNS = (
    "future_lap_1",
    "future_lap_2",
    "future_mean_pace",
    "target_pace_delta",
    "target_evaluable",
)
EVENT_COLUMNS = EVENT_METADATA_COLUMNS + EVENT_FEATURE_COLUMNS + EVENT_TARGET_COLUMNS

STEP_FEATURE_NAMES = (
    "lap_time_s",
    "sector_1_s",
    "sector_2_s",
    "sector_3_s",
    "tyre_age_laps",
    "stint_lap_index",
    "compound_ord",
    "is_soft",
    "is_medium",
    "is_hard",
    "fresh_tyre",
    "lap_number",
    "track_temp_asof",
    "gap_ahead_on_track_s",
    "laps_since_prev_step",
)
CONTEXT_FEATURE_NAMES = (
    "tyre_age_laps",
    "stint_lap_index",
    "compound_ord",
    "is_soft",
    "is_medium",
    "is_hard",
    "fresh_tyre",
    "lap_number",
    "laps_since_prev_step",
    "track_temp_asof_prev_lap",
)
SEQUENCE_TARGET_NAMES = ("y_delta", "y_lap_time")
SEQUENCE_INDEX_COLUMNS = (
    "sample_id",
    "season",
    "race_id",
    "circuit_id",
    "driver_id",
    "target_lap_number",
    "crosses_pit",
    "jump_position",
    "rebound_event_id",
    "rebound_step",
)
ROLLOUT_INDEX_COLUMNS = (
    "event_id",
    "season",
    "race_id",
    "driver_id",
    "array_index",
    "included",
    "exclusion_reason",
)


def _number(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    try:
        result = float(value)
    except (TypeError, ValueError):
        return None
    return result if np.isfinite(result) else None


def _integer(value: Any) -> int | None:
    number = _number(value)
    return int(number) if number is not None else None


def _boolean(value: Any) -> bool | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text in {"true", "1"}:
        return True
    if text in {"false", "0"}:
        return False
    return None


def _compound(value: Any) -> str | None:
    if value is None or pd.isna(value):
        return None
    text = str(value).strip().upper()
    return text if text in COMPOUND_ORD else None


def _compound_ordinal(value: Any) -> float:
    compound = _compound(value)
    return COMPOUND_ORD[compound] if compound is not None else np.nan


def _one_hot(value: Any, compound: str) -> float:
    observed = _compound(value)
    if observed is None:
        return np.nan
    return float(observed == compound)


def validate_input_path(
    path: str | Path,
    root: Path = ROOT,
    authorize_holdout: bool = False,
) -> Path:
    """Resolve a processed input and require authorization for 2026 paths."""
    candidate = Path(path)
    if any(part.lower() == "holdout" for part in candidate.parts):
        raise ValueError(f"Phase 07 does not read raw holdout paths: {path}")
    if any("2026" in part for part in candidate.parts) and not authorize_holdout:
        raise ValueError(f"Season 2026 requires --authorize-holdout: {path}")
    resolved = candidate if candidate.is_absolute() else root / candidate
    resolved = resolved.resolve()
    try:
        resolved.relative_to(root.resolve())
    except ValueError as exc:
        raise ValueError(f"Phase 07 input must be inside the repository: {path}") from exc
    return resolved


def _read_csv(path: Path, authorize_holdout: bool = False) -> pd.DataFrame:
    return pd.read_csv(
        validate_input_path(path, authorize_holdout=authorize_holdout),
        low_memory=False,
    )


def _rows_by_lap(laps: pd.DataFrame) -> dict[tuple[str, str, int], dict[str, Any]]:
    result: dict[tuple[str, str, int], dict[str, Any]] = {}
    for row in laps.to_dict(orient="records"):
        lap_number = _integer(row.get("lap_number"))
        if lap_number is None:
            continue
        key = (str(row.get("race_id")), str(row.get("driver_id")), lap_number)
        result[key] = row
    return result


def _lap_group(
    rows_by_lap: dict[tuple[str, str, int], dict[str, Any]],
    race_id: Any,
    driver_id: Any,
) -> dict[int, dict[str, Any]]:
    race, driver = str(race_id), str(driver_id)
    return {
        lap: row
        for (row_race, row_driver, lap), row in rows_by_lap.items()
        if row_race == race and row_driver == driver
    }


def _is_clean(row: dict[str, Any] | None) -> bool:
    return row is not None and _boolean(row.get("is_clean_racing_lap")) is True


def _lap_time_slope(rows: Iterable[dict[str, Any]]) -> float:
    values = [
        (_number(row.get("stint_lap_index")), _number(row.get("lap_time_seconds")))
        for row in rows
    ]
    valid = [(x, y) for x, y in values if x is not None and y is not None]
    if len(valid) < 5 or len({x for x, _ in valid}) < 2:
        return np.nan
    return float(np.polyfit([x for x, _ in valid], [y for _, y in valid], 1)[0])


def build_circuit_priors(
    season: str,
    prior_events: pd.DataFrame | None,
    prior_laps: pd.DataFrame | None,
    race_flags: dict[str, Any] | None = None,
) -> dict[str, tuple[int, float]]:
    if season == "2023" or prior_events is None or prior_laps is None:
        return {}
    race_flags = race_flags or {}
    race_circuit = (
        prior_laps[["race_id", "circuit_id"]]
        .dropna()
        .drop_duplicates("race_id")
        .set_index("race_id")["circuit_id"]
        .to_dict()
    )
    blocked_circuits = {
        str(circuit)
        for race_id, circuit in race_circuit.items()
        if race_flags.get(str(race_id), {}).get("mandated_stint_limit_laps") is not None
    }
    events = prior_events.copy()
    events["target_evaluable"] = events["target_evaluable"].map(_boolean)
    events["target_pace_delta"] = pd.to_numeric(events["target_pace_delta"], errors="coerce")
    events["circuit_id"] = events["race_id"].map(race_circuit)
    events = events.loc[~events["circuit_id"].astype(str).isin(blocked_circuits)]
    valid = events.loc[
        events["target_evaluable"].eq(True)
        & events["target_pace_delta"].notna()
        & events["circuit_id"].notna()
    ]
    grouped = valid.groupby("circuit_id")["target_pace_delta"]
    priors = {
        str(circuit): (int(values.count()), float(values.median()))
        for circuit, values in grouped
    }
    priors.update({circuit: (np.nan, np.nan) for circuit in blocked_circuits})
    return priors


def recompute_event_pace_features(
    event: dict[str, Any],
    old_clean_laps: list[dict[str, Any]] | None,
    out_lap_time: float | None,
) -> dict[str, float]:
    previous = [_number(event.get(f"previous_lap_{index}")) for index in (1, 2, 3)]
    previous_valid = [value for value in previous if value is not None]
    has_previous_mean = (
        len(previous_valid) == 3 and all(value > 0 for value in previous_valid)
    )
    previous_mean = float(np.mean(previous_valid)) if has_previous_mean else np.nan
    previous_std = (
        float(np.std(previous_valid, ddof=1)) if len(previous_valid) == 3 else np.nan
    )
    previous_slope = (
        previous[2] - previous[0]
        if previous[0] is not None and previous[2] is not None
        else np.nan
    )
    if old_clean_laps is None:
        stint_best = _number(event.get("stint_best_clean_lap"))
    else:
        clean_times = [
            value
            for lap in old_clean_laps
            if (value := _number(lap.get("lap_time_seconds"))) is not None
        ]
        stint_best = min(clean_times) if clean_times else None
    if stint_best is None:
        stint_best = np.nan
    stint_loss = (
        previous_mean - stint_best
        if np.isfinite(previous_mean) and np.isfinite(stint_best)
        else np.nan
    )
    out_vs_previous = (
        out_lap_time - previous_mean
        if out_lap_time is not None and np.isfinite(previous_mean)
        else np.nan
    )
    return {
        "previous_mean_pace": previous_mean,
        "previous_std": previous_std,
        "previous_slope": previous_slope,
        "stint_best_clean_lap": stint_best,
        "stint_loss_s": stint_loss,
        "out_lap_vs_prev_mean_s": out_vs_previous,
    }


def build_event_features(
    events: pd.DataFrame,
    laps: pd.DataFrame,
    season: str,
    race_flags: dict[str, Any],
    circuit_priors: dict[str, tuple[int, float]] | None = None,
    recompute_pace_from_laps: bool = False,
) -> pd.DataFrame:
    """Build ordered event rows, deriving every feature from at-or-before-cutoff data."""
    rows_by_lap = _rows_by_lap(laps)
    circuit_priors = circuit_priors or {}
    records: list[dict[str, Any]] = []
    for event in events.to_dict(orient="records"):
        race_id = str(event["race_id"])
        driver_id = str(event["driver_id"])
        pit_in = _integer(event.get("pit_in_lap"))
        pit_out = _integer(event.get("pit_out_lap"))
        cutoff = _number(event.get("prediction_session_time"))
        if pit_in is None or pit_out is None or cutoff is None:
            raise ValueError(f"Eligible event lacks pit laps or prediction time: {event['event_id']}")
        group = _lap_group(rows_by_lap, race_id, driver_id)
        in_row = group.get(pit_in)
        out_row = group.get(pit_out)
        if out_row is None:
            raise ValueError(f"Eligible event has no canonical out-lap: {event['event_id']}")
        out_end = _number(out_row.get("lap_end_time"))
        if out_end is None or not np.isclose(out_end, cutoff):
            raise ValueError(f"Out-lap end does not match prediction cutoff for {event['event_id']}")

        old_stint = _integer(event.get("old_stint_number"))
        old_clean = [
            row
            for lap, row in group.items()
            if pit_in is not None
            and lap < pit_in
            and _integer(row.get("stint_number")) == old_stint
            and _is_clean(row)
            and _number(row.get("lap_end_time")) is not None
            and _number(row.get("lap_end_time")) <= cutoff
        ]
        old_clean.sort(key=lambda row: _integer(row.get("lap_number")) or 0)
        old_slope = _lap_time_slope(old_clean)

        pin_time = _number(in_row.get("pit_in_time")) if in_row else None
        pout_time = _number(out_row.get("pit_out_time")) if out_row else None
        pit_lane_time = pout_time - pin_time if pin_time is not None and pout_time is not None else np.nan
        out_lap_time = _number(out_row.get("lap_time_seconds")) if out_row else None
        pace_features = recompute_event_pace_features(
            event,
            old_clean if recompute_pace_from_laps else None,
            out_lap_time,
        )
        previous = [
            _number(event.get(f"previous_lap_{i}")) for i in (1, 2, 3)
        ]
        compound_old = _compound(event.get("old_compound"))
        compound_new = _compound(event.get("new_compound"))
        circuit = str(out_row.get("circuit_id", "")) if out_row else ""
        if not circuit:
            circuit = str(event.get("circuit_id", ""))
        prior_n, prior_median = circuit_priors.get(circuit, (0, np.nan))
        current_race_limited = (
            race_flags.get(race_id, {}).get("mandated_stint_limit_laps") is not None
        )
        if season == "2023" or current_race_limited:
            prior_n, prior_median = np.nan, np.nan

        out_lap_number = pit_out
        five_back = group.get(out_lap_number - 5) if out_lap_number is not None else None
        out_temp = _number(out_row.get("track_temp_asof")) if out_row else None
        prior_temp = _number(five_back.get("track_temp_asof")) if five_back else None
        temp_change = out_temp - prior_temp if out_temp is not None and prior_temp is not None else np.nan

        record: dict[str, Any] = {
            "event_id": event["event_id"],
            "season": int(season),
            "race_id": race_id,
            "circuit_id": circuit or np.nan,
            "driver_id": driver_id,
            "team": event.get("team"),
            "transition": f"{compound_old}>{compound_new}" if compound_old and compound_new else np.nan,
            "mandated_stint_limit_laps": race_flags.get(race_id, {}).get("mandated_stint_limit_laps"),
            "old_compound_ord": _compound_ordinal(compound_old),
            "new_compound_ord": _compound_ordinal(compound_new),
            "compound_step": (
                COMPOUND_ORD[compound_new] - COMPOUND_ORD[compound_old]
                if compound_old in COMPOUND_ORD and compound_new in COMPOUND_ORD
                else np.nan
            ),
            "old_is_soft": _one_hot(compound_old, "SOFT"),
            "old_is_medium": _one_hot(compound_old, "MEDIUM"),
            "old_is_hard": _one_hot(compound_old, "HARD"),
            "new_is_soft": _one_hot(compound_new, "SOFT"),
            "new_is_medium": _one_hot(compound_new, "MEDIUM"),
            "new_is_hard": _one_hot(compound_new, "HARD"),
            "old_tyre_age": _integer(event.get("old_tyre_age")),
            "replacement_tyre_age": _integer(event.get("replacement_tyre_age")),
            "new_tyre_fresh": _boolean(event.get("new_tyre_fresh")),
            "same_compound": _boolean(event.get("same_compound")),
            "previous_lap_1": previous[0],
            "previous_lap_2": previous[1],
            "previous_lap_3": previous[2],
            "previous_mean_pace": pace_features["previous_mean_pace"],
            "previous_std": pace_features["previous_std"],
            "previous_slope": pace_features["previous_slope"],
            "old_stint_clean_laps": _integer(event.get("old_stint_clean_laps")),
            "stint_best_clean_lap": pace_features["stint_best_clean_lap"],
            "stint_loss_s": pace_features["stint_loss_s"],
            "old_stint_deg_slope_s_per_lap": old_slope,
            "pit_lane_time_s": pit_lane_time,
            "out_lap_time_s": out_lap_time,
            "out_lap_vs_prev_mean_s": pace_features["out_lap_vs_prev_mean_s"],
            "pit_window_yellow": _boolean(event.get("pit_window_yellow")),
            "pit_in_lap": pit_in,
            "position_at_outlap": _integer(out_row.get("position")) if out_row else None,
            "gap_ahead_at_outlap_s": _number(event.get("gap_ahead_at_outlap_s")),
            "race_ctx_n": _integer(event.get("race_ctx_n")),
            "race_ctx_median_delta": _number(event.get("race_ctx_median_delta")),
            "circuit_prior_n": prior_n,
            "circuit_prior_median_delta": prior_median,
            "track_temp": out_temp,
            "air_temp": _number(out_row.get("air_temp_asof")) if out_row else None,
            "humidity": _number(out_row.get("humidity_asof")) if out_row else None,
            "track_temp_change_5": temp_change,
            "future_lap_1": _number(event.get("future_lap_1")),
            "future_lap_2": _number(event.get("future_lap_2")),
            "future_mean_pace": _number(event.get("future_mean_pace")),
            "target_pace_delta": _number(event.get("target_pace_delta")),
            "target_evaluable": _boolean(event.get("target_evaluable")) is True,
        }
        records.append(record)
    return pd.DataFrame.from_records(records, columns=EVENT_COLUMNS)


def _step_features(row: dict[str, Any], laps_since: int) -> list[float]:
    compound = _compound(row.get("tyre_compound"))
    fresh = _boolean(row.get("fresh_tyre"))
    values: list[Any] = [
        _number(row.get("lap_time_seconds")),
        _number(row.get("sector_1_seconds")),
        _number(row.get("sector_2_seconds")),
        _number(row.get("sector_3_seconds")),
        _number(row.get("tyre_age_laps")),
        _number(row.get("stint_lap_index")),
        _compound_ordinal(compound),
        _one_hot(compound, "SOFT"),
        _one_hot(compound, "MEDIUM"),
        _one_hot(compound, "HARD"),
        float(fresh) if fresh is not None else np.nan,
        _number(row.get("lap_number")),
        _number(row.get("track_temp_asof")),
        _number(row.get("gap_ahead_on_track_s")),
        float(laps_since),
    ]
    return [float(value) if value is not None else np.nan for value in values]


def _context_from_last_history(
    last_history: dict[str, Any],
    target_lap_number: int,
    laps_since: int,
) -> list[float]:
    """Project only known history context forward; never read the target row."""
    compound = _compound(last_history.get("tyre_compound"))
    age = _number(last_history.get("tyre_age_laps"))
    stint_index = _number(last_history.get("stint_lap_index"))
    fresh = _boolean(last_history.get("fresh_tyre"))
    temp = _number(last_history.get("track_temp_asof"))
    values: list[Any] = [
        age + laps_since if age is not None else np.nan,
        stint_index + laps_since if stint_index is not None else np.nan,
        _compound_ordinal(compound),
        _one_hot(compound, "SOFT"),
        _one_hot(compound, "MEDIUM"),
        _one_hot(compound, "HARD"),
        float(fresh) if fresh is not None else np.nan,
        float(target_lap_number),
        float(laps_since),
        temp,
    ]
    return [float(value) if value is not None else np.nan for value in values]


def _context_at_target_start(
    last_history: dict[str, Any],
    target_row: dict[str, Any],
    target_lap_number: int,
    laps_since: int,
    jump_position: int,
    rows_by_lap: dict[tuple[str, str, int], dict[str, Any]],
) -> list[float]:
    if jump_position != 5:
        return _context_from_last_history(last_history, target_lap_number, laps_since)

    race_id = str(target_row["race_id"])
    driver_id = str(target_row["driver_id"])
    pin = _integer(last_history.get("lap_number"))
    pit_in_lap = pin + 1 if pin is not None else None
    pit_out_lap = pit_in_lap + 1 if pit_in_lap is not None else None
    out_row = (
        rows_by_lap.get((race_id, driver_id, pit_out_lap))
        if pit_out_lap is not None
        else None
    )
    if out_row is None:
        raise ValueError("Verified target-boundary pit jump has no canonical out-lap.")
    target_start = _number(target_row.get("lap_start_time"))
    out_end = _number(out_row.get("lap_end_time"))
    if target_start is None or out_end is None or out_end > target_start:
        raise ValueError("Out-lap context is not available at the target-lap start.")
    return _rollout_context(out_row, target_lap_number, laps_since)


def _verified_jumps(events: pd.DataFrame) -> set[tuple[str, str, int, int]]:
    jumps: set[tuple[str, str, int, int]] = set()
    for event in events.to_dict(orient="records"):
        if _boolean(event.get("prediction_eligible")) is not True:
            continue
        pin, pout = _integer(event.get("pit_in_lap")), _integer(event.get("pit_out_lap"))
        if pin is None or pout != pin + 1:
            continue
        jumps.add((str(event["race_id"]), str(event["driver_id"]), pin, pout))
    return jumps


def _rebound_lap_map(events: pd.DataFrame) -> dict[tuple[str, str, int], tuple[str, int]]:
    result: dict[tuple[str, str, int], tuple[str, int]] = {}
    for event in events.to_dict(orient="records"):
        if _boolean(event.get("prediction_eligible")) is not True:
            continue
        out_lap = _integer(event.get("pit_out_lap"))
        if out_lap is None:
            continue
        for step in (1, 2):
            result[(str(event["race_id"]), str(event["driver_id"]), out_lap + step)] = (
                str(event["event_id"]),
                step,
            )
    return result


def build_sequence_windows(
    laps: pd.DataFrame,
    events: pd.DataFrame,
    season: str,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Create five-lap inputs whose context is derived only from history."""
    verified_jumps = _verified_jumps(events)
    rebound_map = _rebound_lap_map(events)
    rows_by_lap = _rows_by_lap(laps)
    sample_x: list[list[list[float]]] = []
    sample_ctx: list[list[float]] = []
    y_delta: list[float] = []
    y_lap_time: list[float] = []
    indices: list[dict[str, Any]] = []
    sort_cols = ["race_id", "driver_id", "lap_number"]
    clean = laps.loc[laps["is_clean_racing_lap"].map(_boolean).eq(True)].copy()
    clean = clean.sort_values(sort_cols, kind="mergesort")
    for (_, _), group in clean.groupby(["race_id", "driver_id"], sort=True):
        rows = group.to_dict(orient="records")
        for start in range(max(0, len(rows) - 5)):
            six = rows[start : start + 6]
            if len(six) != 6:
                continue
            lap_numbers = [_integer(row.get("lap_number")) for row in six]
            if any(lap is None for lap in lap_numbers):
                continue
            gaps = [lap_numbers[i + 1] - lap_numbers[i] for i in range(5)]
            pit_gap_positions: list[int] = []
            valid = True
            for gap_index, gap in enumerate(gaps):
                if gap == 1:
                    continue
                if gap != 3:
                    valid = False
                    break
                race_id = str(six[gap_index]["race_id"])
                driver_id = str(six[gap_index]["driver_id"])
                pin = lap_numbers[gap_index] + 1
                pout = pin + 1
                if (race_id, driver_id, pin, pout) not in verified_jumps:
                    valid = False
                    break
                pit_gap_positions.append(gap_index)
            if not valid or len(pit_gap_positions) > 1:
                continue

            steps = [
                _step_features(row, 0 if index == 0 else gaps[index - 1])
                for index, row in enumerate(six[:5])
            ]
            history_end_times = [_number(row.get("lap_end_time")) for row in six[:5]]
            if any(value is None for value in history_end_times):
                continue
            if any(
                history_end_times[index] > history_end_times[index + 1]
                for index in range(4)
            ):
                continue
            target_row = six[5]
            target_time = _number(target_row.get("lap_time_seconds"))
            last_history_time = _number(six[4].get("lap_time_seconds"))
            if target_time is None or last_history_time is None:
                continue
            target_lap = int(lap_numbers[5])
            jump_position = pit_gap_positions[0] + 1 if pit_gap_positions else 0
            context = _context_at_target_start(
                six[4],
                target_row,
                target_lap,
                gaps[4],
                jump_position,
                rows_by_lap,
            )
            sample_id = f"{season}_{six[5]['race_id']}_{six[5]['driver_id']}_lap_{target_lap}"
            rebound_event, rebound_step = rebound_map.get(
                (str(six[5]["race_id"]), str(six[5]["driver_id"]), target_lap),
                ("", ""),
            )
            sample_x.append(steps)
            sample_ctx.append(context)
            y_lap_time.append(target_time)
            y_delta.append(target_time - last_history_time)
            indices.append(
                {
                    "sample_id": sample_id,
                    "season": int(season),
                    "race_id": str(six[5]["race_id"]),
                    "circuit_id": six[5].get("circuit_id"),
                    "driver_id": str(six[5]["driver_id"]),
                    "target_lap_number": target_lap,
                    "crosses_pit": bool(pit_gap_positions),
                    "jump_position": jump_position,
                    "rebound_event_id": rebound_event,
                    "rebound_step": rebound_step,
                }
            )

    arrays = {
        "X_seq": np.asarray(sample_x, dtype=np.float64).reshape((-1, 5, 15)),
        "X_ctx": np.asarray(sample_ctx, dtype=np.float64).reshape((-1, 10)),
        "y_delta": np.asarray(y_delta, dtype=np.float64),
        "y_lap_time": np.asarray(y_lap_time, dtype=np.float64),
        "step_feature_names": np.asarray(STEP_FEATURE_NAMES, dtype=str),
        "ctx_feature_names": np.asarray(CONTEXT_FEATURE_NAMES, dtype=str),
    }
    return arrays, pd.DataFrame(indices, columns=SEQUENCE_INDEX_COLUMNS)


def _rollout_context(
    out_row: dict[str, Any],
    target_lap: int,
    laps_since: int,
) -> list[float]:
    compound = _compound(out_row.get("tyre_compound"))
    age = _number(out_row.get("tyre_age_laps"))
    stint_index = _number(out_row.get("stint_lap_index"))
    fresh = _boolean(out_row.get("fresh_tyre"))
    temp = _number(out_row.get("track_temp_asof"))
    out_lap = _integer(out_row.get("lap_number"))
    lap_age_increment = target_lap - out_lap if out_lap is not None else None
    values: list[Any] = [
        age + lap_age_increment if age is not None and lap_age_increment is not None else np.nan,
        stint_index + lap_age_increment if stint_index is not None and lap_age_increment is not None else np.nan,
        _compound_ordinal(compound),
        _one_hot(compound, "SOFT"),
        _one_hot(compound, "MEDIUM"),
        _one_hot(compound, "HARD"),
        float(fresh) if fresh is not None else np.nan,
        float(target_lap),
        float(laps_since),
        temp,
    ]
    return [float(value) if value is not None else np.nan for value in values]


def build_rollout_set(
    events: pd.DataFrame,
    laps: pd.DataFrame,
    season: str,
) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Build rollout inputs from pre-pit history plus values known on the out-lap."""
    rows_by_lap = _rows_by_lap(laps)
    x_hist: list[list[list[float]]] = []
    x_ctx_1: list[list[float]] = []
    x_ctx_2: list[list[float]] = []
    future_1: list[float] = []
    future_2: list[float] = []
    target_delta: list[float] = []
    target_evaluable: list[bool] = []
    index_records: list[dict[str, Any]] = []

    sorted_events = events.sort_values("event_id", kind="mergesort")
    for event in sorted_events.to_dict(orient="records"):
        event_id = str(event["event_id"])
        race_id, driver_id = str(event["race_id"]), str(event["driver_id"])
        pin, pout = _integer(event.get("pit_in_lap")), _integer(event.get("pit_out_lap"))
        cutoff = _number(event.get("prediction_session_time"))
        group = _lap_group(rows_by_lap, race_id, driver_id)
        reason = ""
        history: list[dict[str, Any]] = []
        if pin is None or pout != pin + 1:
            reason = "invalid_pit_lap_pair"
        elif cutoff is None:
            reason = "missing_prediction_time"
        else:
            for lap_number in range(pin - 5, pin):
                row = group.get(lap_number)
                if row is None:
                    reason = "missing_pre_pit_history_lap"
                    break
                if not _is_clean(row):
                    reason = "unclean_pre_pit_history_lap"
                    break
                if _integer(row.get("stint_number")) != _integer(event.get("old_stint_number")):
                    reason = "pre_pit_history_not_old_stint"
                    break
                end_time = _number(row.get("lap_end_time"))
                if end_time is None or end_time > cutoff:
                    reason = "pre_pit_history_after_cutoff"
                    break
                history.append(row)
            out_row = group.get(pout)
            if not reason and out_row is None:
                reason = "missing_out_lap"
            elif not reason:
                out_end = _number(out_row.get("lap_end_time"))
                if out_end is None or out_end > cutoff:
                    reason = "out_lap_after_cutoff"

        array_index: int | None = None
        if not reason:
            out_row = group[pout]
            array_index = len(x_hist)
            steps = [_step_features(row, 0 if i == 0 else 1) for i, row in enumerate(history)]
            x_hist.append(steps)
            x_ctx_1.append(_rollout_context(out_row, pout + 1, 3))
            x_ctx_2.append(_rollout_context(out_row, pout + 2, 1))
            future_1_value = _number(event.get("future_lap_1"))
            future_2_value = _number(event.get("future_lap_2"))
            target_delta_value = _number(event.get("target_pace_delta"))
            future_1.append(future_1_value if future_1_value is not None else np.nan)
            future_2.append(future_2_value if future_2_value is not None else np.nan)
            target_delta.append(target_delta_value if target_delta_value is not None else np.nan)
            target_evaluable.append(_boolean(event.get("target_evaluable")) is True)
        index_records.append(
            {
                "event_id": event_id,
                "season": int(season),
                "race_id": race_id,
                "driver_id": driver_id,
                "array_index": array_index,
                "included": not reason,
                "exclusion_reason": reason,
            }
        )

    arrays = {
        "X_hist": np.asarray(x_hist, dtype=np.float64).reshape((-1, 5, 15)),
        "X_ctx_step1": np.asarray(x_ctx_1, dtype=np.float64).reshape((-1, 10)),
        "X_ctx_step2": np.asarray(x_ctx_2, dtype=np.float64).reshape((-1, 10)),
        "future_lap_1": np.asarray(future_1, dtype=np.float64),
        "future_lap_2": np.asarray(future_2, dtype=np.float64),
        "target_pace_delta": np.asarray(target_delta, dtype=np.float64),
        "target_evaluable": np.asarray(target_evaluable, dtype=np.bool_),
        "step_feature_names": np.asarray(STEP_FEATURE_NAMES, dtype=str),
        "ctx_feature_names": np.asarray(CONTEXT_FEATURE_NAMES, dtype=str),
    }
    return arrays, pd.DataFrame(index_records, columns=ROLLOUT_INDEX_COLUMNS)


def _column_spec(
    name: str,
    dataset: str,
    group: str,
    unit: str,
    formula: str,
    source_columns: list[str],
    as_of_evidence: str,
    availability: str = "2023-2025",
) -> dict[str, Any]:
    return {
        "name": name,
        "dataset": dataset,
        "group": group,
        "unit": unit,
        "formula": formula,
        "source_columns": source_columns,
        "as_of_evidence": as_of_evidence,
        "availability": availability,
    }


def feature_schema_document() -> dict[str, Any]:
    event_meta = {
        "event_id": ("identifier", "Stable extracted pit-stop identifier.", ["event_id"]),
        "season": ("year", "Calendar season.", ["season"]),
        "race_id": ("identifier", "Race identifier.", ["race_id"]),
        "circuit_id": ("identifier", "Static circuit identifier.", ["circuit_id"]),
        "driver_id": ("identifier", "Driver identifier.", ["driver_id"]),
        "team": ("category", "Team assigned for the race.", ["team"]),
        "transition": ("category", "Old compound followed by new compound.", ["old_compound", "new_compound"]),
        "mandated_stint_limit_laps": ("laps", "Race tyre-set stint limit from student-supplied race regulations; otherwise null.", ["race_id", "race_flags.json"]),
    }
    event_features: dict[str, tuple[str, str, list[str], str]] = {
        "old_compound_ord": ("ordinal", "SOFT=0, MEDIUM=1, HARD=2.", ["old_compound"], "Old compound selected before pit-in."),
        "new_compound_ord": ("ordinal", "SOFT=0, MEDIUM=1, HARD=2.", ["new_compound"], "New compound selected by the out-lap."),
        "compound_step": ("ordinal steps", "new_compound_ord - old_compound_ord.", ["old_compound", "new_compound"], "Both compounds are known by the end of the out-lap."),
        "old_is_soft": ("boolean", "Old compound equals SOFT.", ["old_compound"], "Old compound selected before pit-in."),
        "old_is_medium": ("boolean", "Old compound equals MEDIUM.", ["old_compound"], "Old compound selected before pit-in."),
        "old_is_hard": ("boolean", "Old compound equals HARD.", ["old_compound"], "Old compound selected before pit-in."),
        "new_is_soft": ("boolean", "New compound equals SOFT.", ["new_compound"], "New compound known by the end of the out-lap."),
        "new_is_medium": ("boolean", "New compound equals MEDIUM.", ["new_compound"], "New compound known by the end of the out-lap."),
        "new_is_hard": ("boolean", "New compound equals HARD.", ["new_compound"], "New compound known by the end of the out-lap."),
        "old_tyre_age": ("laps", "Cumulative tyre-set age on the pit-in lap.", ["old_tyre_age"], "Known on the pit-in lap; tyre age includes earlier sessions and starts at 1 on a fresh set's out-lap."),
        "replacement_tyre_age": ("laps", "Cumulative tyre-set age on the out-lap.", ["replacement_tyre_age"], "Known on the out-lap; tyre age includes earlier sessions and starts at 1 on a fresh set's out-lap."),
        "new_tyre_fresh": ("boolean", "Whether the replacement tyre set is fresh.", ["new_tyre_fresh"], "Known on the out-lap."),
        "same_compound": ("boolean", "Whether old and new compounds match.", ["old_compound", "new_compound"], "Both compounds are known by the end of the out-lap."),
        "previous_lap_1": ("seconds", "Lap time at pit_in_lap-3.", ["previous_lap_1"], "Three clean pre-pit laps only."),
        "previous_lap_2": ("seconds", "Lap time at pit_in_lap-2.", ["previous_lap_2"], "Three clean pre-pit laps only."),
        "previous_lap_3": ("seconds", "Lap time at pit_in_lap-1.", ["previous_lap_3"], "Three clean pre-pit laps only."),
        "previous_mean_pace": ("seconds", "Mean of the three pre-pit lap times.", ["previous_lap_1", "previous_lap_2", "previous_lap_3"], "Three clean pre-pit laps only."),
        "previous_std": ("seconds", "Sample standard deviation of the three pre-pit lap times.", ["previous_lap_1", "previous_lap_2", "previous_lap_3"], "Three clean pre-pit laps only."),
        "previous_slope": ("seconds", "previous_lap_3 - previous_lap_1.", ["previous_lap_1", "previous_lap_3"], "Three clean pre-pit laps only."),
        "old_stint_clean_laps": ("laps", "Count of clean old-stint laps before pit-in.", ["old_stint_clean_laps"], "Old-stint laps ending before pit-in and no later than cutoff."),
        "stint_best_clean_lap": ("seconds", "Fastest clean lap in the old stint before pit-in.", ["stint_best_clean_lap"], "Old-stint clean laps ending before pit-in."),
        "stint_loss_s": ("seconds", "previous_mean_pace - stint_best_clean_lap.", ["previous_mean_pace", "stint_best_clean_lap"], "Both quantities use clean old-stint laps before pit-in."),
        "old_stint_deg_slope_s_per_lap": ("seconds/lap", "Least-squares slope of clean old-stint lap time on stint_lap_index; NaN below five laps.", ["lap_time_seconds", "stint_lap_index", "is_clean_racing_lap"], "Clean old-stint laps before pit-in and at/before cutoff."),
        "pit_lane_time_s": ("seconds", "pit_out_time - pit_in_time; elapsed from pit-lane entry to pit-lane exit, including transit and stationary service.", ["pit_in_time", "pit_out_time"], "Pit markers are observed no later than the out-lap."),
        "out_lap_time_s": ("seconds", "Lap duration on pit_out_lap.", ["lap_time_seconds"], "Out-lap ends at prediction_session_time."),
        "out_lap_vs_prev_mean_s": ("seconds", "out_lap_time_s - previous_mean_pace.", ["lap_time_seconds", "previous_mean_pace"], "Out-lap and pre-pit laps end at/before prediction_session_time."),
        "pit_window_yellow": ("boolean", "Whether pit-in or out-lap had a yellow flag.", ["pit_window_yellow"], "Status observed by the end of the out-lap."),
        "pit_in_lap": ("lap", "Pit-in lap counter; fuel-burn proxy.", ["pit_in_lap"], "Known at pit-in."),
        "position_at_outlap": ("position", "Car position on the out-lap.", ["position"], "Observed on the out-lap, which ends at prediction time."),
        "gap_ahead_at_outlap_s": ("seconds", "Strictly prior on-track gap at the out-lap.", ["gap_ahead_at_outlap_s"], "Canonical gap uses only earlier on-track timing."),
        "race_ctx_n": ("events", "Count of prior evaluable events in this race by prediction time.", ["race_ctx_n"], "Extractor restricts contributing target windows to earlier completion times."),
        "race_ctx_median_delta": ("seconds", "Median target delta from prior completed events in this race.", ["race_ctx_median_delta"], "Extractor restricts contributing target windows to earlier completion times."),
        "circuit_prior_n": ("events", "Prior-season evaluable events at this circuit, unless either race has a mandated stint limit.", ["prior-season target_evaluable", "circuit_id", "race_flags.json"], "Previous season only; no same-season outcomes. NaN when the current or prior race at this circuit has a mandated stint limit."),
        "circuit_prior_median_delta": ("seconds", "Median prior-season target delta at this circuit, unless either race has a mandated stint limit.", ["prior-season target_pace_delta", "circuit_id", "race_flags.json"], "Previous season only; no same-season outcomes. NaN when the current or prior race at this circuit has a mandated stint limit."),
        "track_temp": ("deg C", "Backward-as-of track temperature at out-lap end.", ["track_temp_asof"], "Out-lap weather sample time is no later than the out-lap lap_end_time."),
        "air_temp": ("deg C", "Backward-as-of air temperature at out-lap end.", ["air_temp_asof"], "Out-lap weather sample time is no later than the out-lap lap_end_time."),
        "humidity": ("percent", "Backward-as-of humidity at out-lap end.", ["humidity_asof"], "Out-lap weather sample time is no later than the out-lap lap_end_time."),
        "track_temp_change_5": ("deg C", "Out-lap track_temp_asof minus track_temp_asof five laps earlier; NaN if the earlier lap is missing.", ["track_temp_asof"], "Both weather values are backward-as-of and no later than prediction time."),
    }
    target_specs = {
        "future_lap_1": ("seconds", "Lap time at pit_out_lap+1; outcome only.", ["future_lap_1"]),
        "future_lap_2": ("seconds", "Lap time at pit_out_lap+2; outcome only.", ["future_lap_2"]),
        "future_mean_pace": ("seconds", "Mean of future_lap_1 and future_lap_2; outcome only.", ["future_lap_1", "future_lap_2"]),
        "target_pace_delta": ("seconds", "future_mean_pace - previous_mean_pace; outcome only.", ["future_mean_pace", "previous_mean_pace"]),
        "target_evaluable": ("boolean", "Whether both post-out-lap target laps pass extraction checks.", ["target_evaluable"]),
    }
    columns: list[dict[str, Any]] = []
    for name, (unit, formula, sources) in event_meta.items():
        columns.append(_column_spec(name, "event", "metadata", unit, formula, sources, "Static identity or verified by the end of the out-lap."))
    for name, (unit, formula, sources, evidence) in event_features.items():
        availability = "2024-2025" if name.startswith("circuit_prior") else "2023-2025"
        columns.append(_column_spec(name, "event", "feature", unit, formula, sources, evidence, availability))
    for name, (unit, formula, sources) in target_specs.items():
        columns.append(_column_spec(name, "event", "target", unit, formula, sources, "Future outcome only; never included in an input array."))

    step_units = ["seconds", "seconds", "seconds", "seconds", "laps", "laps", "ordinal", "boolean", "boolean", "boolean", "boolean", "lap", "deg C", "seconds", "laps"]
    step_sources = ["lap_time_seconds", "sector_1_seconds", "sector_2_seconds", "sector_3_seconds", "tyre_age_laps", "stint_lap_index", "tyre_compound", "tyre_compound", "tyre_compound", "tyre_compound", "fresh_tyre", "lap_number", "track_temp_asof", "gap_ahead_on_track_s", "lap_number"]
    for name, unit, source in zip(STEP_FEATURE_NAMES, step_units, step_sources):
        columns.append(_column_spec(name, "sequence", "feature", unit, "Value on this clean history lap; laps_since_prev_step is 0 for the first step, otherwise lap-number difference.", [source], "History lap ends at/before the window cutoff."))
    context_sources = ["tyre_age_laps", "stint_lap_index", "tyre_compound", "tyre_compound", "tyre_compound", "tyre_compound", "fresh_tyre", "lap_number", "lap_number", "track_temp_asof"]
    context_units = ["laps", "laps", "ordinal", "boolean", "boolean", "boolean", "boolean", "lap", "laps", "deg C"]
    for name, unit, source in zip(CONTEXT_FEATURE_NAMES, context_units, context_sources):
        columns.append(_column_spec(name, "sequence_context", "feature", unit, "Projected from the last history lap, or from the verified out-lap for a jump at position 5; no target-row fields are read.", [source], "Known by target-lap start; weather is the latest backward-as-of value available then."))
    for name, unit, formula in (
        ("y_delta", "seconds", "Target lap time minus last history lap time."),
        ("y_lap_time", "seconds", "Raw target lap time."),
    ):
        columns.append(_column_spec(name, "sequence", "target", unit, formula, ["target lap_time_seconds"], "Outcome only; excluded from X_seq and X_ctx."))
    for name, unit, formula in (
        ("future_lap_1", "seconds", "First post-out-lap target lap time."),
        ("future_lap_2", "seconds", "Second post-out-lap target lap time."),
        ("target_pace_delta", "seconds", "Event target from the extraction table."),
        ("target_evaluable", "boolean", "Event evaluability flag."),
    ):
        columns.append(_column_spec(name, "rollout", "target", unit, formula, [name], "Outcome only; excluded from all rollout input arrays."))
    sequence_index_specs = (
        ("sample_id", "identifier", "Stable race-driver-target-lap sample key.", ["race_id", "driver_id", "target_lap_number"]),
        ("season", "year", "Calendar season.", ["season"]),
        ("race_id", "identifier", "Race identifier.", ["race_id"]),
        ("circuit_id", "identifier", "Static circuit identifier.", ["circuit_id"]),
        ("driver_id", "identifier", "Driver identifier.", ["driver_id"]),
        ("target_lap_number", "lap", "Lap number of the outcome row.", ["lap_number"]),
        ("crosses_pit", "boolean", "Whether the sample crosses one verified pit jump at any of the five gaps.", ["verified event pit markers"]),
        ("jump_position", "position", "0=no jump; 1-4=jump inside history; 5=jump between final history lap and target.", ["verified event pit markers"]),
        ("rebound_event_id", "identifier", "Matching eligible rebound event or empty.", ["event_id", "pit_out_lap"]),
        ("rebound_step", "step", "1 or 2 when the target lap matches a rebound event; otherwise empty.", ["pit_out_lap", "lap_number"]),
    )
    for name, unit, formula, sources in sequence_index_specs:
        columns.append(_column_spec(name, "sequence_index", "metadata", unit, formula, sources, "Sample identity/coverage metadata; never an input array."))
    rollout_index_specs = (
        ("event_id", "identifier", "Eligible event identifier.", ["event_id"]),
        ("season", "year", "Calendar season.", ["season"]),
        ("race_id", "identifier", "Race identifier.", ["race_id"]),
        ("driver_id", "identifier", "Driver identifier.", ["driver_id"]),
        ("array_index", "index", "Row in rollout arrays, empty when excluded.", ["event_id"]),
        ("included", "boolean", "Whether all five pre-pit laps pass the history requirement.", ["canonical clean flags"]),
        ("exclusion_reason", "category", "Reason an event did not enter the rollout arrays.", ["canonical clean flags", "pit markers"]),
    )
    for name, unit, formula, sources in rollout_index_specs:
        columns.append(_column_spec(name, "rollout_index", "metadata", unit, formula, sources, "Event availability/coverage metadata; never an input array."))

    return {
        "schema_version": 1,
        "compound_encoding": {"SOFT": 0, "MEDIUM": 1, "HARD": 2, "one_hot_order": ["SOFT", "MEDIUM", "HARD"]},
        "tyre_age_definition": "tyre_age_laps counts laps on the set including laps from earlier sessions and starts at 1 on the out-lap of a fresh set; it is not race laps on this stint.",
        "pit_time_definition": "pit_in_time is session-relative pit-lane entry and pit_out_time is session-relative pit-lane exit. Their difference includes pit-lane transit and stationary service between those markers.",
        "prediction_cutoff": "Event features: end of out-lap. Sequence history: end of final history lap. Sequence target context: start of target lap. Rollout contexts reuse only the out-lap values available at the event cutoff.",
        "columns": columns,
        "event_columns": list(EVENT_COLUMNS),
        "sequence": {
            "step_features": list(STEP_FEATURE_NAMES),
            "context_features": list(CONTEXT_FEATURE_NAMES),
            "target_columns": list(SEQUENCE_TARGET_NAMES),
            "array_shapes": {"X_seq": ["N", 5, 15], "X_ctx": ["N", 10], "y_delta": ["N"], "y_lap_time": ["N"]},
            "index_columns": list(SEQUENCE_INDEX_COLUMNS),
            "pit_jump_rule": "At most one verified pit jump may occur at any of the five gaps. History features are as-of the end of the last history lap; target context is as-of target-lap start, using the verified out-lap for jump_position 5.",
        },
        "rollout": {
            "input_arrays": {"X_hist": ["N", 5, 15], "X_ctx_step1": ["N", 10], "X_ctx_step2": ["N", 10]},
            "target_arrays": {
                "future_lap_1": ["N"],
                "future_lap_2": ["N"],
                "target_pace_delta": ["N"],
                "target_evaluable": ["N"],
            },
            "index_columns": list(ROLLOUT_INDEX_COLUMNS),
            "history_rule": "Exactly pit_in_lap-5 through pit_in_lap-1, all clean and in the old stint.",
        },
    }


def _race_flags_for_laps(laps: pd.DataFrame) -> dict[str, Any]:
    race_ids = sorted(laps["race_id"].dropna().astype(str).unique())
    return {
        "source": "student-supplied, from the race-weekend tyre regulations",
        "races": {
            race_id: {"mandated_stint_limit_laps": MANDATED_LIMITS.get(race_id)}
            for race_id in race_ids
        },
    }


def _missing_rates(frame: pd.DataFrame, columns: Iterable[str]) -> dict[str, float]:
    if frame.empty:
        return {name: 0.0 for name in columns}
    return {
        name: round(float(frame[name].isna().mean() * 100), 4)
        for name in columns
        if name in frame.columns
    }


def _write_report(
    seasons: tuple[str, ...],
    output_rows: dict[str, dict[str, int]],
    missing: dict[str, dict[str, dict[str, float]]],
    seq_stats: dict[str, dict[str, Any]],
    rollout_coverage: dict[str, dict[str, int]],
    report_path: Path | None = None,
) -> None:
    holdout_was_processed = "2026" in seasons
    lines = [
        "# REBOUND Phase 07 — Feature Engineering",
        "",
        (
            "This phase builds feature inputs and structural datasets only; it does not fit, score, or compare models. "
            "The owner processed the 2026 holdout after explicit authorization."
            if holdout_was_processed
            else "This phase builds feature inputs and structural datasets only; it does not fit, score, or compare models. 2025 target outcomes are present only where required by the output schemas and are not summarized here. The 2026 holdout was not opened."
        ),
        "",
        "## Output row counts",
        "",
        "| Season | Event features | Sequence windows | Rollout included | Rollout index events |",
        "|---:|---:|---:|---:|---:|",
    ]
    for season in seasons:
        counts = output_rows[season]
        lines.append(
            f"| {season} | {counts['events']} | {counts['sequences']} | "
            f"{counts['rollouts']} | {counts['rollout_index']} |"
        )
    lines.extend(["", "## Sequence coverage", ""])
    lines.extend(
        [
            "| Season | Samples | Cross-pit share | Jump 0 | Jump 1 | Jump 2 | Jump 3 | Jump 4 | Jump 5 | Rebound step 1 |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for season in seasons:
        stats = seq_stats[season]
        lines.append(
            f"| {season} | {stats['samples']} | {stats['crosses_pit_share']:.4f} | "
            + " | ".join(str(stats["jump_counts"][position]) for position in range(6))
            + f" | {stats['rebound_step_1']} |"
        )
    lines.extend(
        [
            "",
            "Overlapping windows within a race are expected for time-series data. Splits must be by season or race, never by sample.",
            "",
            "A pit jump at position 5 ends the history immediately before pit-in; the target context is populated from the verified out-lap, available at the start of the target lap. This supplies the first clean post-stop lap case while keeping all history features before the pit stop.",
            "",
            "## Rollout coverage (2023–2024)",
            "",
            "| Season | Eligible event rows | Target-evaluable events | Rollout included | Target-evaluable and included |",
            "|---:|---:|---:|---:|---:|",
        ]
    )
    for season in seasons:
        if season not in ("2023", "2024"):
            continue
        counts = rollout_coverage[season]
        lines.append(
            f"| {season} | {counts['eligible']} | {counts['evaluable']} | "
            f"{counts['included']} | {counts['evaluable_included']} |"
        )
    lines.extend(
        [
            "",
            "At the end of the out-lap, the first future lap has not happened. The step-2 rollout context therefore contains no observed first-lap time; the student must feed the model's own first-lap prediction into the rollout.",
            "",
            "## Input missing-value rates (%)",
            "",
            "Rates exclude target columns. The 2025 section reports feature missingness only; no 2025 target values or distributions are summarized.",
            "",
        ]
    )
    for season in seasons:
        lines.extend([f"### {season}", "", "| Dataset / feature | Missing (%) |", "|---|---:|"])
        for dataset, rates in missing[season].items():
            lines.extend(f"| {dataset}.{feature} | {rate:.4f} |" for feature, rate in rates.items())
        lines.append("")

    whole_season_nan: list[str] = []
    for season in seasons:
        for dataset, rates in missing[season].items():
            whole_season_nan.extend(
                f"`{dataset}.{name}` in {season}"
                for name, rate in rates.items()
                if rate == 100.0
            )
    lines.extend(["## Features missing for a whole season", ""])
    lines.append(
        "- " + "; ".join(whole_season_nan)
        if whole_season_nan
        else "- None of the reported input features are entirely missing in any season."
    )
    lines.extend(
        [
            "",
            *(["`circuit_prior_n` and `circuit_prior_median_delta` are wholly unavailable in 2023 because the previous-season (2022) event table is outside the project data."] if "2023" in seasons else []),
            "",
            "## How to load the arrays",
            "",
            "```python",
            "import numpy as np",
            "",
            "with np.load('data/processed/seq_windows_2023.npz', allow_pickle=False) as data:",
            "    X_seq = data['X_seq']  # (N, 5, 15)",
            "    X_ctx = data['X_ctx']  # (N, 10)",
            "    y_delta = data['y_delta']  # (N,)",
            "```",
            "",
            "## Feature and timing definitions",
            "",
            "The feature schema documents formulas, units, source columns, availability and as-of evidence for every event and sequence input. `pit_in_time` and `pit_out_time` are session-relative pit-lane entry and exit markers; their difference spans pit-lane transit and stationary service. Tyre age counts laps on the set including earlier sessions and starts at 1 on the out-lap of a fresh set.",
            "",
            "History inputs use only laps through the fifth history lap. For a position-5 pit jump, target context comes from the verified out-lap, which has ended by target-lap start; no value from the target lap itself is used.",
            "",
            "## Race flags",
            "",
            (
                "`mandated_stint_limit_laps` is metadata for sensitivity checks, not a model input. "
                "The supplied regulations set 2023 Qatar to 18 laps, 2025 Qatar to 25 laps, and 2026 Qatar to 27 laps."
                if holdout_was_processed
                else "`mandated_stint_limit_laps` is metadata for sensitivity checks, not a model input. The supplied regulations set 2023 Qatar to 18 laps and 2025 Qatar to 25 laps; all other races are null."
            ),
        ]
    )
    if report_path is None:
        report_name = "feature_engineering_report_2026.md" if holdout_was_processed else "feature_engineering_report.md"
        report_path = ROOT / "reports" / report_name
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def build_all(
    processed_dir: Path = PROCESSED_DIR,
    config_dir: Path = CONFIG_DIR,
    seasons: Iterable[str] = SEASONS,
    authorize_holdout: bool = False,
) -> None:
    """Build feature datasets for development seasons or an authorized 2026 run."""
    if "holdout" in str(processed_dir).lower():
        raise ValueError("Feature outputs cannot be written under a raw holdout path.")
    selected_seasons = tuple(dict.fromkeys(str(season) for season in seasons))
    if not selected_seasons or any(season not in PIPELINE_SEASONS for season in selected_seasons):
        raise ValueError(f"Phase 07 supports only seasons {PIPELINE_SEASONS}; got {selected_seasons}.")
    if "2026" in selected_seasons and not authorize_holdout:
        raise ValueError("Season 2026 requires --authorize-holdout.")
    processed_dir = processed_dir.resolve()
    config_dir = config_dir.resolve()
    config_dir.mkdir(parents=True, exist_ok=True)
    processed_dir.mkdir(parents=True, exist_ok=True)

    input_seasons = set(selected_seasons)
    for season in selected_seasons:
        previous = str(int(season) - 1)
        if previous in PIPELINE_SEASONS:
            input_seasons.add(previous)
    canonical: dict[str, pd.DataFrame] = {}
    events: dict[str, pd.DataFrame] = {}
    for season in PIPELINE_SEASONS:
        if season not in input_seasons:
            continue
        canonical[season] = _read_csv(
            processed_dir / f"canonical_laps_{season}.csv",
            authorize_holdout=authorize_holdout,
        )
        events[season] = _read_csv(
            processed_dir / f"rebound_events_{season}.csv",
            authorize_holdout=authorize_holdout,
        )

    flags = {
        season: _race_flags_for_laps(canonical[season])
        for season in selected_seasons
    }
    race_flags_path = config_dir / "race_flags.json"
    existing_races = {}
    if race_flags_path.exists():
        existing_flags = json.loads(race_flags_path.read_text(encoding="utf-8"))
        existing_races = existing_flags.get("races", {})
    merged_races = dict(existing_races)
    for season in selected_seasons:
        season_races = flags[season]["races"]
        if season == "2026":
            season_races = {
                race_id: race_flag
                for race_id, race_flag in season_races.items()
                if race_flag["mandated_stint_limit_laps"] is not None
            }
        merged_races.update(season_races)
    race_flags_path.write_text(
        json.dumps(
            {
                "source": "student-supplied, from the race-weekend tyre regulations",
                "races": merged_races,
            },
            indent=2,
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )

    output_rows: dict[str, dict[str, int]] = {}
    missing: dict[str, dict[str, dict[str, float]]] = {}
    seq_stats: dict[str, dict[str, Any]] = {}
    rollout_coverage: dict[str, dict[str, int]] = {}

    for season in selected_seasons:
        prior_events = events.get(str(int(season) - 1))
        prior_laps = canonical.get(str(int(season) - 1))
        priors = build_circuit_priors(season, prior_events, prior_laps, merged_races)
        event_features = build_event_features(
            events[season],
            canonical[season],
            season,
            merged_races,
            priors,
        )
        event_path = processed_dir / f"rebound_features_{season}.csv"
        event_features.to_csv(event_path, index=False)

        seq_arrays, seq_index = build_sequence_windows(canonical[season], events[season], season)
        seq_path = processed_dir / f"seq_windows_{season}.npz"
        np.savez_compressed(seq_path, **seq_arrays)
        seq_index.to_csv(processed_dir / f"seq_windows_index_{season}.csv", index=False)

        rollout_arrays, rollout_index = build_rollout_set(events[season], canonical[season], season)
        np.savez_compressed(processed_dir / f"rebound_rollout_{season}.npz", **rollout_arrays)
        rollout_index.to_csv(processed_dir / f"rebound_rollout_index_{season}.csv", index=False)

        included_rollouts = int(rollout_index["included"].sum()) if not rollout_index.empty else 0
        output_rows[season] = {
            "events": len(event_features),
            "sequences": len(seq_index),
            "rollouts": included_rollouts,
            "rollout_index": len(rollout_index),
        }
        missing[season] = {
            "event": _missing_rates(event_features, EVENT_FEATURE_COLUMNS),
            "sequence_step": {
                name: round(float(np.isnan(seq_arrays["X_seq"][:, :, index]).mean() * 100), 4)
                if seq_arrays["X_seq"].shape[0]
                else 0.0
                for index, name in enumerate(STEP_FEATURE_NAMES)
            },
            "sequence_context": {
                name: round(float(np.isnan(seq_arrays["X_ctx"][:, index]).mean() * 100), 4)
                if seq_arrays["X_ctx"].shape[0]
                else 0.0
                for index, name in enumerate(CONTEXT_FEATURE_NAMES)
            },
            "rollout_step": {
                name: round(float(np.isnan(rollout_arrays["X_hist"][:, :, index]).mean() * 100), 4)
                if rollout_arrays["X_hist"].shape[0]
                else 0.0
                for index, name in enumerate(STEP_FEATURE_NAMES)
            },
            "rollout_context": {
                f"{name}_step1": round(float(np.isnan(rollout_arrays["X_ctx_step1"][:, index]).mean() * 100), 4)
                if rollout_arrays["X_ctx_step1"].shape[0]
                else 0.0
                for index, name in enumerate(CONTEXT_FEATURE_NAMES)
            }
            | {
                f"{name}_step2": round(float(np.isnan(rollout_arrays["X_ctx_step2"][:, index]).mean() * 100), 4)
                if rollout_arrays["X_ctx_step2"].shape[0]
                else 0.0
                for index, name in enumerate(CONTEXT_FEATURE_NAMES)
            },
        }
        jump_counts = (
            seq_index["jump_position"]
            .value_counts()
            .reindex(range(6), fill_value=0)
            .astype(int)
            .to_dict()
        )
        seq_stats[season] = {
            "samples": len(seq_index),
            "crosses_pit_share": float(seq_index["crosses_pit"].mean()) if len(seq_index) else 0.0,
            "jump_counts": jump_counts,
            "rebound_step_1": int(pd.to_numeric(seq_index["rebound_step"], errors="coerce").eq(1).sum()),
        }
        if season in ("2023", "2024"):
            evaluable = events[season].loc[
                events[season]["target_evaluable"].map(_boolean).eq(True)
            ]
            included_ids = set(
                rollout_index.loc[rollout_index["included"].map(_boolean).eq(True), "event_id"]
                .astype(str)
            )
            rollout_coverage[season] = {
                "eligible": len(events[season]),
                "evaluable": len(evaluable),
                "included": included_rollouts,
                "evaluable_included": int(evaluable["event_id"].astype(str).isin(included_ids).sum()),
            }

    schema_path = config_dir / "feature_schema.json"
    schema_path.write_text(
        json.dumps(feature_schema_document(), indent=2, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    _write_report(selected_seasons, output_rows, missing, seq_stats, rollout_coverage)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build REBOUND Phase 07 feature datasets.")
    parser.add_argument("--processed-dir", type=Path, default=PROCESSED_DIR)
    parser.add_argument("--config-dir", type=Path, default=CONFIG_DIR)
    parser.add_argument("--seasons", nargs="+", default=list(SEASONS))
    parser.add_argument("--authorize-holdout", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_all(
        args.processed_dir,
        args.config_dir,
        args.seasons,
        authorize_holdout=args.authorize_holdout,
    )
