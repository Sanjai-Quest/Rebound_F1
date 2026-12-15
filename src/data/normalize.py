"""Schema normalization pipeline for REBOUND Phase 03.

Converts verified 2023-2025 raw JSON files (combined `session_laptimes.json`,
individual `<DRV>/laptimes.json`, `weather.json`, `drivers.json`, `rcm.json`,
and `session_info.json`) into canonical CSV tables under `data/interim/`.

The 2026 holdout is processed only with explicit authorization. This module
never removes invalid racing laps or constructs prediction targets.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
from typing import Any
import unicodedata

import pandas as pd


HOLDOUT_SEASONS: frozenset[str] = frozenset({"2026"})
MISSING_TOKENS: frozenset[str] = frozenset({"None", "", "null", "NaN"})


@dataclass
class RaceNormalizationStats:
    """Per-race row count and schema diagnostics."""

    season: int
    race_name: str
    race_id: str
    circuit_id: str
    lap_source_format: str
    input_lap_rows: int
    output_lap_rows: int
    weather_rows: int
    rcm_rows: int
    track_status_rows: int
    duplicate_lap_keys: int
    unrecognized_lap_fields: list[str]
    driver_join_mismatches: int
    weather_after_lap_end_count: int


def slugify_identifier(text: str) -> str:
    """Convert a race or circuit display name into a lowercase ASCII identifier."""
    normalized = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    slug = re.sub(r"[^a-z0-9]+", "_", normalized.lower()).strip("_")
    return slug


def load_schema_config(config_path: Path) -> dict[str, Any]:
    """Load Phase 03 schema mapping configuration JSON."""
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def clean_missing_value(value: Any) -> Any:
    """Convert source missing tokens (such as literal 'None') into Python None."""
    if value is None:
        return None
    if isinstance(value, str) and value in MISSING_TOKENS:
        return None
    return value


def format_utc_iso(value: Any) -> str | None:
    """Normalize ISO 8601 timestamps to UTC ISO string with trailing 'Z'."""
    cleaned = clean_missing_value(value)
    if cleaned is None:
        return None
    text = str(cleaned).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    else:
        dt = dt.astimezone(timezone.utc)
    return dt.isoformat().replace("+00:00", "Z")


def session_seconds_to_utc(t0_utc_iso: str | None, offset_seconds: float | None) -> str | None:
    """Convert session-relative seconds from `t0_date` into a UTC ISO timestamp."""
    if t0_utc_iso is None or offset_seconds is None or pd.isna(offset_seconds):
        return None
    base = datetime.fromisoformat(t0_utc_iso.replace("Z", "+00:00"))
    dt = base + timedelta(seconds=float(offset_seconds))
    return dt.isoformat().replace("+00:00", "Z")


def parse_columnar_json(payload: Any) -> pd.DataFrame:
    """Adapter for column-oriented JSON (`dict[str, list]`) used by TracingInsights."""
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict for columnar JSON, got {type(payload).__name__}")
    if not payload:
        return pd.DataFrame()
    lengths = {len(v) for v in payload.values() if isinstance(v, list)}
    if len(lengths) != 1 or any(not isinstance(v, list) for v in payload.values()):
        raise ValueError("Columnar JSON must map every key to an equal-length list.")
    return pd.DataFrame(payload)


def parse_list_or_columnar_json(payload: Any) -> pd.DataFrame:
    """Adapter supporting both list-oriented (`list[dict]`) and column-oriented JSON."""
    if isinstance(payload, list):
        if not payload:
            return pd.DataFrame()
        if not all(isinstance(row, dict) for row in payload):
            raise ValueError("List-oriented JSON must contain dict objects.")
        return pd.DataFrame(payload)
    if isinstance(payload, dict):
        return parse_columnar_json(payload)
    raise TypeError(f"Unsupported JSON container type: {type(payload).__name__}")


def parse_drivers_json(payload: Any) -> pd.DataFrame:
    """Adapter for nested `drivers.json` (`{"drivers": [...]}` with 2-key or 7-key entries)."""
    if not isinstance(payload, dict) or "drivers" not in payload:
        raise ValueError("drivers.json must be a dict containing a 'drivers' key.")
    entries = payload["drivers"]
    if not isinstance(entries, list):
        raise ValueError("'drivers' field must be a list of driver metadata dicts.")
    df = pd.DataFrame(entries)
    if df.empty:
        return pd.DataFrame(columns=["driver_code", "driver_team", "driver_number_meta"])
    rename_map = {
        "driver": "driver_code",
        "team": "driver_team",
        "dn": "driver_number_meta",
        "fn": "first_name",
        "ln": "last_name",
        "tc": "team_color",
        "url": "headshot_url",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
    for col in ("driver_code", "driver_team", "driver_number_meta"):
        if col not in df.columns:
            df[col] = pd.NA
    return df


def parse_session_info_json(payload: Any) -> dict[str, Any]:
    """Adapter for nested `session_info.json` extracting circuit metadata and status streams."""
    if not isinstance(payload, dict):
        raise ValueError("session_info.json must be a JSON object.")
    info = payload.get("session_info") or {}
    meeting = info.get("Meeting") or {}
    circuit = meeting.get("Circuit") or {}
    t0_utc = format_utc_iso(payload.get("t0_date"))

    track_status_raw = payload.get("track_status") or {}
    if isinstance(track_status_raw, dict) and track_status_raw:
        track_status_df = parse_columnar_json(track_status_raw)
    else:
        track_status_df = pd.DataFrame(columns=["Time", "Status", "Message"])

    return {
        "t0_date_utc": t0_utc,
        "session_start_time": clean_missing_value(payload.get("session_start_time")),
        "total_laps": clean_missing_value(payload.get("total_laps")),
        "meeting_name": meeting.get("Name"),
        "circuit_key": circuit.get("Key"),
        "circuit_short_name": circuit.get("ShortName"),
        "track_status_df": track_status_df,
    }


def load_race_laps_adapter(race_path: Path) -> tuple[pd.DataFrame, str, list[str]]:
    """Load lap records for one race using combined session file or per-driver files."""
    session_laps_path = race_path / "session_laptimes.json"
    if session_laps_path.exists():
        raw_payload = json.loads(session_laps_path.read_text(encoding="utf-8"))
        df = parse_list_or_columnar_json(raw_payload)
        df["source_format"] = "combined_session_laptimes"
        df["source_file"] = session_laps_path.as_posix()
        return df, "combined_session_laptimes", [session_laps_path.as_posix()]

    driver_files = sorted(race_path.glob("*/laptimes.json"))
    if not driver_files:
        raise FileNotFoundError(f"No session_laptimes.json or driver laptimes.json under {race_path}")

    frames: list[pd.DataFrame] = []
    source_files: list[str] = []
    for drv_file in driver_files:
        raw_payload = json.loads(drv_file.read_text(encoding="utf-8"))
        drv_df = parse_list_or_columnar_json(raw_payload)
        drv_df["source_format"] = "per_driver_laptimes"
        drv_df["source_file"] = drv_file.as_posix()
        frames.append(drv_df)
        source_files.append(drv_file.as_posix())

    combined = pd.concat(frames, ignore_index=True)
    return combined, "per_driver_laptimes", source_files


def _to_nullable_float(series: pd.Series) -> pd.Series:
    cleaned = series.map(clean_missing_value)
    return pd.to_numeric(cleaned, errors="raise").astype("float64")


def _to_nullable_int(series: pd.Series) -> pd.Series:
    cleaned = series.map(clean_missing_value)
    return pd.to_numeric(cleaned, errors="raise").astype("Int64")


def _to_nullable_bool(series: pd.Series) -> pd.Series:
    def _coerce(val: Any) -> Any:
        val = clean_missing_value(val)
        if val is None:
            return pd.NA
        if isinstance(val, bool):
            return val
        if isinstance(val, str):
            low = val.lower()
            if low == "true":
                return True
            if low == "false":
                return False
        raise ValueError(f"Cannot coerce boolean value: {val!r}")

    return pd.Series([_coerce(v) for v in series], index=series.index, dtype="boolean")


def normalize_race_laps(
    season: int,
    race_name: str,
    race_path: Path,
    config: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame | None, RaceNormalizationStats]:
    """Normalize all verified JSON tables for a single race without filtering laps."""
    race_id = f"{season}_{slugify_identifier(race_name)}"

    # Resolve circuit_id from session_info.json where available, else config lookup.
    session_info_path = race_path / "session_info.json"
    session_meta: dict[str, Any] | None = None
    if session_info_path.exists():
        session_meta = parse_session_info_json(
            json.loads(session_info_path.read_text(encoding="utf-8"))
        )
        circuit_short = session_meta.get("circuit_short_name")
    else:
        circuit_short = None

    if not circuit_short:
        circuit_entry = config["race_circuit_metadata"].get(race_name)
        if circuit_entry:
            circuit_short = circuit_entry["circuit_name"]
        else:
            circuit_short = race_name
    circuit_id = slugify_identifier(str(circuit_short))

    # 1. Load & normalize laps
    raw_laps_df, source_format, _ = load_race_laps_adapter(race_path)
    input_lap_rows = len(raw_laps_df)

    known_lap_sources = set(config["lap_source_to_canonical"].keys()) | set(
        config.get("preserved_unmapped_source_lap_fields", [])
    ) | {"source_format", "source_file"}
    unrecognized_fields = sorted(set(raw_laps_df.columns) - known_lap_sources)

    # 2. Load drivers.json and verify driver metadata join
    drivers_path = race_path / "drivers.json"
    drivers_df = parse_drivers_json(json.loads(drivers_path.read_text(encoding="utf-8")))
    drivers_lookup = drivers_df.drop_duplicates(subset=["driver_code"]).set_index("driver_code")

    mapped = raw_laps_df.rename(columns=config["lap_source_to_canonical"]).copy()
    mapped["season"] = int(season)
    mapped["race_id"] = race_id
    mapped["race_name"] = race_name
    mapped["circuit_id"] = circuit_id
    mapped["driver_code"] = mapped["driver_code"].astype("string")
    mapped["driver_id"] = mapped["driver_code"]

    # Join driver team fallback from drivers.json when missing in laps
    mapped["team"] = mapped["team"].map(clean_missing_value)
    join_mismatches = int((~mapped["driver_code"].isin(drivers_lookup.index)).sum())
    if join_mismatches == 0:
        fallback_team = mapped["driver_code"].map(drivers_lookup["driver_team"])
        mapped["team"] = mapped["team"].fillna(fallback_team)
    mapped["team"] = mapped["team"].astype("string")

    mapped["driver_number"] = mapped["driver_number"].map(clean_missing_value).astype("string")
    mapped["lap_number"] = _to_nullable_int(mapped["lap_number"])

    float_cols = [
        "lap_time_seconds",
        "sector_1_seconds",
        "sector_2_seconds",
        "sector_3_seconds",
        "pit_in_time",
        "pit_out_time",
        "lap_start_time",
        "lap_end_time",
        "track_temperature",
        "air_temperature",
        "humidity",
        "wind_speed",
        "pressure",
        "weather_sample_time",
        "sector_1_session_time",
        "sector_2_session_time",
        "sector_3_session_time",
    ]
    for col in float_cols:
        mapped[col] = _to_nullable_float(mapped[col])

    for int_col in ("stint_number", "tyre_age_laps", "wind_direction", "position"):
        mapped[int_col] = _to_nullable_int(mapped[int_col])

    for bool_col in (
        "fresh_tyre",
        "timing_is_accurate",
        "rainfall",
        "is_personal_best",
        "lap_deleted",
        "is_fastf1_generated",
    ):
        mapped[bool_col] = _to_nullable_bool(mapped[bool_col])

    mapped["tyre_compound"] = mapped["tyre_compound"].map(clean_missing_value).astype("string")
    mapped["track_status"] = mapped["track_status"].map(clean_missing_value).astype("string")
    mapped["lap_deleted_reason"] = mapped["lap_deleted_reason"].map(clean_missing_value).astype("string")
    mapped["lap_start_utc"] = pd.Series(
        [format_utc_iso(v) for v in mapped["lap_start_utc"]],
        index=mapped.index,
        dtype="string",
    )

    canonical_cols = config["canonical_lap_columns"]
    laps_out = mapped[canonical_cols].sort_values(
        by=["season", "race_id", "driver_id", "lap_number"], kind="mergesort"
    ).reset_index(drop=True)

    duplicate_count = int(
        laps_out.duplicated(subset=["season", "race_id", "driver_id", "lap_number"]).sum()
    )
    weather_after_lap_end = int(
        (
            laps_out["weather_sample_time"].notna()
            & laps_out["lap_end_time"].notna()
            & (laps_out["weather_sample_time"] > laps_out["lap_end_time"])
        ).sum()
    )

    # 3. Normalize separate weather table
    weather_path = race_path / "weather.json"
    raw_weather_df = parse_list_or_columnar_json(json.loads(weather_path.read_text(encoding="utf-8")))
    t0_utc = session_meta["t0_date_utc"] if session_meta else None
    weather_out = pd.DataFrame(
        {
            "season": int(season),
            "race_id": race_id,
            "race_name": race_name,
            "circuit_id": circuit_id,
            "weather_time_seconds": _to_nullable_float(raw_weather_df["wT"]),
            "weather_utc": pd.Series(
                [
                    session_seconds_to_utc(t0_utc, t)
                    for t in _to_nullable_float(raw_weather_df["wT"])
                ],
                dtype="string",
            ),
            "air_temperature": _to_nullable_float(raw_weather_df["wAT"]),
            "track_temperature": _to_nullable_float(raw_weather_df["wTT"]),
            "humidity": _to_nullable_float(raw_weather_df["wH"]),
            "pressure": _to_nullable_float(raw_weather_df["wP"]),
            "rainfall": _to_nullable_bool(raw_weather_df["wR"]),
            "wind_direction": _to_nullable_int(raw_weather_df["wWD"]),
            "wind_speed": _to_nullable_float(raw_weather_df["wWS"]),
            "source_file": weather_path.as_posix(),
        }
    )

    # 4. Normalize separate race-control messages table
    rcm_path = race_path / "rcm.json"
    raw_rcm_df = parse_list_or_columnar_json(json.loads(rcm_path.read_text(encoding="utf-8")))
    rcm_out = pd.DataFrame(
        {
            "season": int(season),
            "race_id": race_id,
            "race_name": race_name,
            "circuit_id": circuit_id,
            "rcm_time_utc": pd.Series(
                [format_utc_iso(v) for v in raw_rcm_df["time"]],
                dtype="string",
            ),
            "category": raw_rcm_df["cat"].map(clean_missing_value).astype("string"),
            "message": raw_rcm_df["msg"].map(clean_missing_value).astype("string"),
            "status": raw_rcm_df["status"].map(clean_missing_value).astype("string"),
            "flag": raw_rcm_df["flag"].map(clean_missing_value).astype("string"),
            "scope": raw_rcm_df["scope"].map(clean_missing_value).astype("string"),
            "sector": _to_nullable_float(raw_rcm_df["sector"]),
            "driver_number": raw_rcm_df["dNum"].map(clean_missing_value).astype("string"),
            "lap_number": _to_nullable_float(raw_rcm_df["lap"]).astype("Int64"),
            "source_file": rcm_path.as_posix(),
        }
    )

    # 5. Normalize separate track_status table from session_info.json when available
    track_status_out: pd.DataFrame | None = None
    track_status_rows = 0
    if session_meta is not None and not session_meta["track_status_df"].empty:
        ts_df = session_meta["track_status_df"]
        ts_seconds = _to_nullable_float(ts_df["Time"])
        track_status_out = pd.DataFrame(
            {
                "season": int(season),
                "race_id": race_id,
                "race_name": race_name,
                "circuit_id": circuit_id,
                "status_time_seconds": ts_seconds,
                "status_time_utc": pd.Series(
                    [session_seconds_to_utc(t0_utc, t) for t in ts_seconds],
                    dtype="string",
                ),
                "status_code": ts_df["Status"].map(clean_missing_value).astype("string"),
                "status_message": ts_df["Message"].map(clean_missing_value).astype("string"),
                "source_file": session_info_path.as_posix(),
            }
        )
        track_status_rows = len(track_status_out)

    stats = RaceNormalizationStats(
        season=int(season),
        race_name=race_name,
        race_id=race_id,
        circuit_id=circuit_id,
        lap_source_format=source_format,
        input_lap_rows=input_lap_rows,
        output_lap_rows=len(laps_out),
        weather_rows=len(weather_out),
        rcm_rows=len(rcm_out),
        track_status_rows=track_status_rows,
        duplicate_lap_keys=duplicate_count,
        unrecognized_lap_fields=unrecognized_fields,
        driver_join_mismatches=join_mismatches,
        weather_after_lap_end_count=weather_after_lap_end,
    )
    return laps_out, weather_out, rcm_out, track_status_out, stats


def normalize_season(
    season: str,
    config: dict[str, Any],
    authorize_holdout: bool = False,
) -> dict[str, Any]:
    """Normalize all races for one development season and write CSV tables to `data/interim/`."""
    authorized_2026 = season in HOLDOUT_SEASONS and authorize_holdout
    forbidden_by_config = season in config.get("forbidden_holdout_seasons", [])
    if (season in HOLDOUT_SEASONS and not authorize_holdout) or (
        forbidden_by_config and not authorized_2026
    ):
        raise ValueError(f"Holdout season {season} is strictly isolated and forbidden in Phase 03.")

    raw_root = (
        Path(config.get("holdout_dir", "data/holdout"))
        if season in HOLDOUT_SEASONS
        else Path(config["raw_dir"])
    )
    raw_season_dir = raw_root / season
    if not raw_season_dir.exists():
        raise FileNotFoundError(f"Raw season directory not found: {raw_season_dir}")

    interim_dir = Path(config["interim_dir"])
    interim_dir.mkdir(parents=True, exist_ok=True)

    lap_frames: list[pd.DataFrame] = []
    weather_frames: list[pd.DataFrame] = []
    rcm_frames: list[pd.DataFrame] = []
    ts_frames: list[pd.DataFrame] = []
    race_stats: list[dict[str, Any]] = []

    for race_dir in sorted(d for d in raw_season_dir.iterdir() if d.is_dir()):
        race_path = race_dir / "Race"
        laps_df, weather_df, rcm_df, ts_df, stats = normalize_race_laps(
            season=int(season),
            race_name=race_dir.name,
            race_path=race_path,
            config=config,
        )
        lap_frames.append(laps_df)
        weather_frames.append(weather_df)
        rcm_frames.append(rcm_df)
        if ts_df is not None:
            ts_frames.append(ts_df)
        race_stats.append(stats.__dict__)

    season_laps = pd.concat(lap_frames, ignore_index=True)
    season_weather = pd.concat(weather_frames, ignore_index=True)
    season_rcm = pd.concat(rcm_frames, ignore_index=True)

    laps_path = interim_dir / f"normalized_laps_{season}.csv"
    weather_path = interim_dir / f"normalized_weather_{season}.csv"
    rcm_path = interim_dir / f"normalized_rcm_{season}.csv"

    season_laps.to_csv(laps_path, index=False)
    season_weather.to_csv(weather_path, index=False)
    season_rcm.to_csv(rcm_path, index=False)

    ts_path_str = None
    ts_total_rows = 0
    if ts_frames:
        season_ts = pd.concat(ts_frames, ignore_index=True)
        ts_path = interim_dir / f"normalized_track_status_{season}.csv"
        season_ts.to_csv(ts_path, index=False)
        ts_path_str = ts_path.as_posix()
        ts_total_rows = len(season_ts)

    return {
        "season": int(season),
        "races_processed": len(race_stats),
        "input_lap_rows": sum(r["input_lap_rows"] for r in race_stats),
        "output_lap_rows": len(season_laps),
        "weather_rows": len(season_weather),
        "rcm_rows": len(season_rcm),
        "track_status_rows": ts_total_rows,
        "duplicate_lap_keys": int(
            season_laps.duplicated(subset=["season", "race_id", "driver_id", "lap_number"]).sum()
        ),
        "driver_join_mismatches": sum(r["driver_join_mismatches"] for r in race_stats),
        "weather_after_lap_end_count": sum(r["weather_after_lap_end_count"] for r in race_stats),
        "unrecognized_lap_fields": sorted(
            {f for r in race_stats for f in r["unrecognized_lap_fields"]}
        ),
        "outputs": {
            "laps": laps_path.as_posix(),
            "weather": weather_path.as_posix(),
            "rcm": rcm_path.as_posix(),
            "track_status": ts_path_str,
        },
        "races": race_stats,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for Phase 03 schema normalization."""
    parser = argparse.ArgumentParser(description="REBOUND Phase 03 JSON schema normalization.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/schema_mapping.json"),
        help="Path to schema mapping configuration JSON.",
    )
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=None,
        help="Development seasons to normalize (2023 2024 2025). Holdout 2026 is rejected.",
    )
    parser.add_argument("--authorize-holdout", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run Phase 03 normalization across configured development seasons."""
    args = parse_args()
    config = load_schema_config(args.config)
    seasons = args.seasons or config["development_seasons"]
    if any(str(season) in HOLDOUT_SEASONS for season in seasons) and not args.authorize_holdout:
        raise ValueError("Season 2026 requires --authorize-holdout.")

    summary: dict[str, Any] = {"seasons": {}}
    for season in seasons:
        print(f"Normalizing season {season}...")
        season_summary = normalize_season(str(season), config, args.authorize_holdout)
        summary["seasons"][str(season)] = season_summary
        print(
            f"  -> races={season_summary['races_processed']}, "
            f"in_laps={season_summary['input_lap_rows']}, "
            f"out_laps={season_summary['output_lap_rows']}, "
            f"dups={season_summary['duplicate_lap_keys']}, "
            f"weather={season_summary['weather_rows']}, "
            f"rcm={season_summary['rcm_rows']}, "
            f"track_status={season_summary['track_status_rows']}"
        )

    summary_path = Path(config["summary_json"])
    if any(str(season) in HOLDOUT_SEASONS for season in seasons):
        summary_path = summary_path.with_name(f"{summary_path.stem}_2026{summary_path.suffix}")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote normalization summary to {summary_path}")


if __name__ == "__main__":
    main()
