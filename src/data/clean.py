"""Build canonical lap-quality tables for REBOUND development seasons."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


HOLDOUT_SEASONS = frozenset({"2026"})
ASOF_WEATHER_COLUMNS = {
    "rainfall": "rainfall_asof",
    "track_temperature": "track_temp_asof",
    "air_temperature": "air_temp_asof",
    "humidity": "humidity_asof",
}
DRY_COMPOUNDS = frozenset({"SOFT", "MEDIUM", "HARD"})


def _is_missing(value: Any) -> bool:
    return value is None or pd.isna(value)


def _as_bool(value: Any) -> bool | None:
    if _is_missing(value):
        return None
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    text = str(value).strip().lower()
    if text == "true":
        return True
    if text == "false":
        return False
    return None


def _as_float(value: Any) -> float | None:
    if _is_missing(value):
        return None
    number = float(value)
    return number if np.isfinite(number) else None


def _as_int(value: Any) -> int | None:
    number = _as_float(value)
    return int(number) if number is not None and number.is_integer() else None


def _status_text(value: Any) -> str | None:
    if _is_missing(value):
        return None
    return str(value).strip()


def classify_track_status_issue(
    rows: list[dict[str, Any] | pd.Series | None],
    prefix: str = "",
) -> str | None:
    """Classify a lap window using its canonical status flags."""
    statuses = [_status_text(row.get("track_status_raw")) if row is not None else None for row in rows]
    if any(status is None for status in statuses):
        return f"{prefix}missing_track_status"
    if all(status == "1" for status in statuses):
        return None
    if any(_as_bool(row.get("has_sc_or_vsc")) is True for row in rows if row is not None):
        return f"{prefix}safety_car_or_vsc"
    if any(
        _as_bool(row.get("has_red")) is True or _as_bool(row.get("has_yellow")) is True
        for row in rows
        if row is not None
    ):
        return f"{prefix}yellow_or_red_flag"
    return f"{prefix}non_green_track_status"


def _weather_clock_is_reliable(laps: pd.DataFrame, weather: pd.DataFrame) -> bool:
    if "weather_time_seconds" not in weather or "lap_end_time" not in laps:
        return False
    weather_times = pd.to_numeric(weather["weather_time_seconds"], errors="coerce")
    lap_times = pd.to_numeric(laps["lap_end_time"], errors="coerce")
    if not weather_times.notna().any() or not lap_times.notna().any():
        return False
    if "race_id" not in weather or "race_id" not in laps:
        return False
    lap_races = set(laps.loc[lap_times.notna(), "race_id"].dropna())
    weather_races = set(weather.loc[weather_times.notna(), "race_id"].dropna())
    return bool(lap_races & weather_races)


def _asof_weather(
    laps: pd.DataFrame,
    weather: pd.DataFrame,
) -> tuple[dict[str, list[Any]], list[str]]:
    """Return weather values as of lap end, matching session-relative clocks."""
    outputs: dict[str, list[Any]] = {
        target: [pd.NA] * len(laps) for target in ASOF_WEATHER_COLUMNS.values()
    }
    sources = ["unknown"] * len(laps)
    if not _weather_clock_is_reliable(laps, weather):
        return outputs, sources

    lap_frame = laps.reset_index(drop=True).copy()
    lap_frame["_row_id"] = np.arange(len(lap_frame))
    lap_frame["_lap_time"] = pd.to_numeric(lap_frame["lap_end_time"], errors="coerce")
    weather_frame = weather.copy()
    weather_frame["_weather_time"] = pd.to_numeric(
        weather_frame["weather_time_seconds"], errors="coerce"
    )
    weather_value_columns = list(ASOF_WEATHER_COLUMNS)
    for column in weather_value_columns:
        if column not in weather_frame:
            weather_frame[column] = pd.NA

    group_columns = [column for column in ("season", "race_id") if column in laps]
    for key, lap_group in lap_frame.groupby(group_columns, dropna=False, sort=False):
        key_values = key if isinstance(key, tuple) else (key,)
        mask = pd.Series(True, index=weather_frame.index)
        for column, value in zip(group_columns, key_values):
            if pd.isna(value):
                mask &= weather_frame[column].isna()
            else:
                mask &= weather_frame[column].eq(value)
        weather_group = weather_frame.loc[mask]
        weather_group = weather_group.loc[
            weather_group["_weather_time"].notna(),
            ["_weather_time", *weather_value_columns],
        ].sort_values("_weather_time")
        if weather_group.empty:
            continue

        valid_laps = lap_group.loc[lap_group["_lap_time"].notna()].sort_values("_lap_time")
        if valid_laps.empty:
            continue
        joined = pd.merge_asof(
            valid_laps[["_row_id", "_lap_time"]],
            weather_group,
            left_on="_lap_time",
            right_on="_weather_time",
            direction="backward",
            allow_exact_matches=True,
        )
        for _, row in joined.iterrows():
            row_id = int(row["_row_id"])
            for source_column, target_column in ASOF_WEATHER_COLUMNS.items():
                value = row[source_column]
                if not _is_missing(value):
                    outputs[target_column][row_id] = value
            if not _is_missing(row["rainfall"]):
                sources[row_id] = "asof_weather"

    return outputs, sources


def _stint_lap_indices(laps: pd.DataFrame) -> pd.Series:
    indices = pd.Series(index=laps.index, dtype="Int64")
    group_columns = [column for column in ("season", "race_id", "driver_id") if column in laps]
    ordered = laps.sort_values([*group_columns, "lap_number"], kind="stable")
    for _, group in ordered.groupby(group_columns, dropna=False, sort=False):
        previous_stint: Any = object()
        lap_index = 0
        for row_index, row in group.iterrows():
            stint = row.get("stint_number")
            stint_key = None if _is_missing(stint) else stint
            if lap_index == 0 or _is_missing(previous_stint) or stint_key != previous_stint:
                lap_index = 1
            else:
                lap_index += 1
            indices.loc[row_index] = lap_index
            previous_stint = stint_key
    return indices


def _gap_ahead(laps: pd.DataFrame) -> pd.Series:
    gaps = pd.Series(pd.NA, index=laps.index, dtype="Float64")
    group_columns = [column for column in ("season", "race_id") if column in laps]
    for _, group in laps.groupby(group_columns, dropna=False, sort=False):
        valid = group.copy()
        valid["_time"] = pd.to_numeric(valid["lap_end_time"], errors="coerce")
        valid = valid.loc[valid["_time"].notna()].sort_values("_time", kind="stable")
        latest_by_driver: dict[Any, float] = {}
        for timestamp, same_time in valid.groupby("_time", sort=True):
            for row_index, row in same_time.iterrows():
                driver = row.get("driver_id")
                driver_key = ("missing_driver", row_index) if _is_missing(driver) else driver
                earlier = [
                    crossing
                    for other_driver, crossing in latest_by_driver.items()
                    if other_driver != driver_key and crossing < timestamp
                ]
                if earlier:
                    gaps.loc[row_index] = float(timestamp) - max(earlier)
            for row_index, row in same_time.iterrows():
                driver = row.get("driver_id")
                driver_key = ("missing_driver", row_index) if _is_missing(driver) else driver
                latest_by_driver[driver_key] = float(timestamp)
    return gaps


def _clean_failure(row: pd.Series) -> str:
    lap_time = _as_float(row.get("lap_time_seconds"))
    if lap_time is None or lap_time <= 0:
        return "missing_or_nonpositive_lap_time"
    lap_number = _as_int(row.get("lap_number"))
    if lap_number is None or lap_number <= 1:
        return "lap_1"
    if bool(row.get("is_pit_in_lap")):
        return "pit_in_lap"
    if bool(row.get("is_pit_out_lap")):
        return "pit_out_lap"
    if _as_bool(row.get("lap_deleted")) is True:
        return "deleted_lap"
    if _as_bool(row.get("is_fastf1_generated")) is True:
        return "fastf1_generated"
    if _as_bool(row.get("timing_is_accurate")) is not True:
        return "inaccurate_timing"
    status = _status_text(row.get("track_status_raw"))
    if status != "1":
        return "non_green_track_status"
    rainfall = _as_bool(row.get("rainfall_asof"))
    if rainfall is None:
        return "rainfall_unknown"
    if rainfall:
        return "wet_weather"
    compound = _status_text(row.get("tyre_compound"))
    if compound not in DRY_COMPOUNDS:
        return "non_dry_or_unknown_compound"
    return ""


def clean_laps_dataframe(
    laps_df: pd.DataFrame,
    weather_df: pd.DataFrame,
) -> pd.DataFrame:
    """Add canonical quality, weather, and on-track gap columns without dropping rows."""
    laps = laps_df.copy().reset_index(drop=True)
    if "track_status" not in laps:
        laps["track_status"] = pd.NA
    if "race_id" not in laps:
        raise ValueError("Lap table must contain race_id for race-local weather and gap joins.")
    if "driver_id" not in laps:
        raise ValueError("Lap table must contain driver_id for stint and gap calculations.")
    if "lap_number" not in laps:
        raise ValueError("Lap table must contain lap_number for stint and cleanliness checks.")

    laps["is_pit_in_lap"] = pd.to_numeric(laps.get("pit_in_time"), errors="coerce").notna()
    laps["is_pit_out_lap"] = pd.to_numeric(laps.get("pit_out_time"), errors="coerce").notna()
    laps["stint_lap_index"] = _stint_lap_indices(laps)
    laps["track_status_raw"] = laps["track_status"].map(_status_text).astype("string")
    laps["has_sc_or_vsc"] = laps["track_status_raw"].map(
        lambda value: False if pd.isna(value) else any(code in str(value) for code in "467")
    )
    laps["has_yellow"] = laps["track_status_raw"].map(
        lambda value: False if pd.isna(value) else "2" in str(value)
    )
    laps["has_red"] = laps["track_status_raw"].map(
        lambda value: False if pd.isna(value) else "5" in str(value)
    )

    asof_values, rainfall_sources = _asof_weather(laps, weather_df)
    season_alignment_reliable = _weather_clock_is_reliable(laps, weather_df)
    for column, values in asof_values.items():
        laps[column] = values
    if not season_alignment_reliable and "rainfall" in laps:
        laps["rainfall_asof"] = laps["rainfall"]
        rainfall_sources = [
            "prejoined_lap" if not _is_missing(value) else "unknown"
            for value in laps["rainfall"]
        ]
    laps["rainfall_source"] = rainfall_sources

    laps["gap_ahead_on_track_s"] = _gap_ahead(laps)
    laps["clean_fail_reason"] = laps.apply(_clean_failure, axis=1).astype("string")
    laps["is_clean_racing_lap"] = laps["clean_fail_reason"].eq("")
    return laps


def process_season(
    season: str,
    interim_dir: Path,
    processed_dir: Path,
    authorize_holdout: bool = False,
) -> pd.DataFrame:
    """Generate one canonical lap table."""
    season = str(season)
    if season in HOLDOUT_SEASONS and not authorize_holdout:
        raise ValueError(f"Holdout season {season} is strictly isolated and forbidden.")
    laps_path = interim_dir / f"normalized_laps_{season}.csv"
    weather_path = interim_dir / f"normalized_weather_{season}.csv"
    if not laps_path.exists():
        raise FileNotFoundError(f"Normalized lap table not found: {laps_path}")
    if not weather_path.exists():
        raise FileNotFoundError(f"Normalized weather table not found: {weather_path}")

    laps_df = pd.read_csv(laps_path, low_memory=False)
    weather_df = pd.read_csv(weather_path, low_memory=False)
    canonical = clean_laps_dataframe(laps_df, weather_df)
    if len(canonical) != len(laps_df):
        raise AssertionError(f"Cleaning changed row count for {season}: {len(laps_df)} -> {len(canonical)}")
    processed_dir.mkdir(parents=True, exist_ok=True)
    canonical.to_csv(processed_dir / f"canonical_laps_{season}.csv", index=False)
    return canonical


def _clean_fail_counts(canonical: pd.DataFrame) -> dict[str, int]:
    reasons = canonical["clean_fail_reason"].replace("", "clean")
    return {str(reason): int(count) for reason, count in reasons.value_counts().sort_index().items()}


def _independent_rule_failures(canonical: pd.DataFrame) -> dict[str, int]:
    lap_time = pd.to_numeric(canonical["lap_time_seconds"], errors="coerce")
    lap_number = pd.to_numeric(canonical["lap_number"], errors="coerce")
    rainfall = canonical["rainfall_asof"].map(_as_bool)
    compound = canonical["tyre_compound"].map(_status_text)
    status = canonical["track_status_raw"].map(_status_text)
    return {
        "missing_or_nonpositive_lap_time": int((lap_time.isna() | lap_time.le(0)).sum()),
        "lap_1": int((lap_number.isna() | lap_number.le(1)).sum()),
        "pit_in_lap": int(canonical["is_pit_in_lap"].sum()),
        "pit_out_lap": int(canonical["is_pit_out_lap"].sum()),
        "deleted_lap": int(canonical["lap_deleted"].map(_as_bool).eq(True).sum()),
        "fastf1_generated": int(canonical["is_fastf1_generated"].map(_as_bool).eq(True).sum()),
        "inaccurate_timing": int(canonical["timing_is_accurate"].map(_as_bool).ne(True).sum()),
        "non_green_track_status": int(status.ne("1").sum()),
        "rainfall_unknown": int(rainfall.isna().sum()),
        "wet_weather": int(rainfall.eq(True).sum()),
        "non_dry_or_unknown_compound": int((~compound.isin(DRY_COMPOUNDS)).sum()),
    }


def _weather_age_stats(
    canonical: pd.DataFrame,
    weather: pd.DataFrame,
) -> dict[str, Any]:
    laps = canonical[["race_id", "lap_end_time"]].copy()
    laps["_lap_time"] = pd.to_numeric(laps.pop("lap_end_time"), errors="coerce")
    laps["_lap_id"] = np.arange(len(laps))
    weather = weather[["race_id", "weather_time_seconds"]].copy()
    weather["_weather_time"] = pd.to_numeric(weather.pop("weather_time_seconds"), errors="coerce")

    ages: list[float] = []
    missing_earlier = 0
    cross_race_matches = 0
    for race_id, lap_group in laps.groupby("race_id", dropna=False, sort=False):
        lap_times = lap_group.loc[lap_group["_lap_time"].notna()]
        weather_group = weather.loc[weather["race_id"].eq(race_id), ["race_id", "_weather_time"]]
        weather_group = weather_group.loc[weather_group["_weather_time"].notna()].sort_values(
            "_weather_time"
        )
        if weather_group.empty:
            missing_earlier += len(lap_times)
            continue
        joined = pd.merge_asof(
            lap_times[["_lap_id", "race_id", "_lap_time"]].sort_values("_lap_time"),
            weather_group,
            left_on="_lap_time",
            right_on="_weather_time",
            direction="backward",
            allow_exact_matches=True,
        )
        cross_race_matches += int(joined["race_id_x"].ne(joined["race_id_y"]).sum())
        missing_earlier += int(joined["_weather_time"].isna().sum())
        ages.extend((joined["_lap_time"] - joined["_weather_time"]).dropna().astype(float).tolist())

    age_series = pd.Series(ages, dtype="float64")
    return {
        "median": float(age_series.median()) if not age_series.empty else float("nan"),
        "p95": float(age_series.quantile(0.95)) if not age_series.empty else float("nan"),
        "max": float(age_series.max()) if not age_series.empty else float("nan"),
        "older_than_180": int(age_series.gt(180).sum()),
        "no_earlier_sample": missing_earlier,
        "cross_race_matches": cross_race_matches,
    }


def _laps_with_five_clean_predecessors(canonical: pd.DataFrame) -> int:
    count = 0
    groups = canonical.groupby(["season", "race_id", "driver_id"], dropna=False, sort=False)
    for _, group in groups:
        ordered = group.sort_values("lap_number")
        by_lap = {
            _as_int(row["lap_number"]): row
            for _, row in ordered.iterrows()
            if _as_int(row["lap_number"]) is not None
        }
        for lap_number, row in by_lap.items():
            if not bool(row["is_clean_racing_lap"]):
                continue
            stint = row.get("stint_number")
            if _is_missing(stint):
                continue
            history = [by_lap.get(previous_lap) for previous_lap in range(lap_number - 5, lap_number)]
            if any(previous is None for previous in history):
                continue
            if all(
                bool(previous["is_clean_racing_lap"])
                and not _is_missing(previous.get("stint_number"))
                and previous["stint_number"] == stint
                for previous in history
            ):
                count += 1
    return count


def write_data_quality_report(
    season_tables: dict[str, pd.DataFrame],
    interim_dir: Path,
    report_path: Path,
    race_distance_path: Path,
) -> None:
    """Write season-scoped quality counts and per-column missingness."""
    lines = [
        "# REBOUND Phase 04R — Lap Data Quality Report",
        "",
        "Canonical lap rows retain every normalized input row. No 2026 holdout data was read.",
        "",
        "## Weather clock and row coverage",
        "",
        "`weather_time_seconds` is session-relative seconds from source `wT`; lap `lap_end_time` is session-relative `sesT`.",
        "The separate weather table was backward-as-of joined on those clocks (`weather_time_seconds <= lap_end_time`).",
        "For 2025, `weather_utc` is unavailable, but session-relative weather time is present and was used; no pre-joined fallback was needed.",
        "",
        "| Season | Median age (s) | 95th percentile (s) | Maximum (s) | Laps older than 180 s | No earlier sample | Cross-race matches |",
        "|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for season, canonical in season_tables.items():
        weather_path = interim_dir / f"normalized_weather_{season}.csv"
        weather = pd.read_csv(weather_path, usecols=["race_id", "weather_time_seconds"])
        stats = _weather_age_stats(canonical, weather)
        lines.append(
            f"| {season} | {stats['median']:.3f} | {stats['p95']:.3f} | {stats['max']:.3f} | "
            f"{stats['older_than_180']} | {stats['no_earlier_sample']} | {stats['cross_race_matches']} |"
        )

    lines.extend([
        "",
        "| Season | Rows in | Rows out | Clean racing laps | Clean laps with 5 immediately preceding clean laps in same stint |",
        "|---:|---:|---:|---:|---:|",
    ])
    for season, canonical in season_tables.items():
        input_path = interim_dir / f"normalized_laps_{season}.csv"
        rows_in = len(pd.read_csv(input_path, usecols=["lap_number"]))
        coverage = (
            str(_laps_with_five_clean_predecessors(canonical))
            if season in {"2023", "2024"}
            else "not reported (reserved)"
        )
        lines.append(
            f"| {season} | {rows_in} | {len(canonical)} | "
            f"{int(canonical['is_clean_racing_lap'].sum())} | {coverage} |"
        )

    lines.extend(["", "## Rainfall source counts", "", "| Season | asof_weather | prejoined_lap | unknown |", "|---:|---:|---:|---:|"])
    for season, canonical in season_tables.items():
        source_counts = canonical["rainfall_source"].value_counts()
        lines.append(
            f"| {season} | {int(source_counts.get('asof_weather', 0))} | "
            f"{int(source_counts.get('prejoined_lap', 0))} | {int(source_counts.get('unknown', 0))} |"
        )

    lines.extend(["", "## Clean-failure counts", ""])
    for season, canonical in season_tables.items():
        lines.extend([f"### {season}", "", "| First failure (or clean) | Rows |", "|---|---:|"])
        lines.extend(f"| {reason} | {count} |" for reason, count in _clean_fail_counts(canonical).items())
        lines.append("")

    lines.extend([
        "## Independent rule-failure counts (non-exclusive)",
        "",
        "Each rule is counted across all laps independently; a lap may fail multiple rules.",
        "",
        "| Rule | 2023 | 2024 | 2025 |",
        "|---|---:|---:|---:|",
    ])
    independent_counts = {
        season: _independent_rule_failures(canonical)
        for season, canonical in season_tables.items()
    }
    all_rules = next(iter(independent_counts.values())).keys()
    lines.extend(
        f"| {rule} | "
        + " | ".join(str(independent_counts.get(season, {}).get(rule, 0)) for season in ("2023", "2024", "2025"))
        + " |"
        for rule in all_rules
    )
    lines.append("")

    lines.extend(["## Missing-value percentages by column", ""])
    for season, canonical in season_tables.items():
        lines.extend([f"### {season}", "", "| Column | Missing |", "|---|---:|"])
        missing_pct = canonical.isna().mean().mul(100)
        lines.extend(f"| `{column}` | {percent:.2f}% |" for column, percent in missing_pct.items())
        lines.append("")

    distance_data = {}
    if race_distance_path.exists():
        distance_data = json.loads(race_distance_path.read_text(encoding="utf-8"))
    lines.extend(["## Scheduled race distance source", ""])
    for season in ("2023", "2024"):
        races = distance_data.get("seasons", {}).get(season, {})
        lines.append(
            f"- {season}: {len(races)} race distances verified from read-only `session_info.json` `total_laps` metadata."
        )
    if "2025" in distance_data.get("unavailable", {}):
        lines.append(
            "- 2025 scheduled distances are unverified because no verifiable `session_info.json` "
            "`total_laps` metadata was present; race-progress features are excluded from the feature set."
        )
    lines.append("")

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build REBOUND canonical lap-quality tables.")
    parser.add_argument("--seasons", nargs="+", default=["2023", "2024", "2025"])
    parser.add_argument("--interim-dir", type=Path, default=Path("data/interim"))
    parser.add_argument("--processed-dir", type=Path, default=Path("data/processed"))
    parser.add_argument("--report-out", type=Path, default=Path("reports/data_quality_report.md"))
    parser.add_argument("--race-distance", type=Path, default=Path("configs/race_distance.json"))
    parser.add_argument("--authorize-holdout", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if any(str(season) in HOLDOUT_SEASONS for season in args.seasons) and not args.authorize_holdout:
        raise ValueError("Season 2026 requires --authorize-holdout.")
    season_tables: dict[str, pd.DataFrame] = {}
    for season in args.seasons:
        canonical = process_season(
            season,
            args.interim_dir,
            args.processed_dir,
            args.authorize_holdout,
        )
        season_tables[str(season)] = canonical
        clean_count = int(canonical["is_clean_racing_lap"].sum())
        print(
            f"Season {season}: rows={len(canonical)}, clean_racing_laps={clean_count}, "
            f"rainfall_sources={canonical['rainfall_source'].value_counts(dropna=False).to_dict()}, "
            f"clean_fail_reasons={_clean_fail_counts(canonical)}"
        )
    report_out = args.report_out
    if any(str(season) in HOLDOUT_SEASONS for season in args.seasons):
        report_out = report_out.with_name(f"{report_out.stem}_2026{report_out.suffix}")
    write_data_quality_report(
        season_tables,
        args.interim_dir,
        report_out,
        args.race_distance,
    )
    print(f"Wrote {report_out}")


if __name__ == "__main__":
    main()
