"""Automated unit tests for REBOUND Phase 03 schema normalization."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

from src.data.normalize import (
    clean_missing_value,
    format_utc_iso,
    load_race_laps_adapter,
    load_schema_config,
    normalize_race_laps,
    normalize_season,
    parse_columnar_json,
    parse_drivers_json,
    parse_list_or_columnar_json,
    parse_session_info_json,
    session_seconds_to_utc,
)


def _minimal_lap_row(drv: str = "VER", lap: int = 1, wt: float = 3450.0) -> dict:
    return {
        "time": 92.5 if lap > 1 else "None",
        "lap": lap,
        "compound": "MEDIUM" if lap > 1 else "None",
        "stint": 1 if lap > 1 else "None",
        "s1": "None" if lap == 1 else 28.1,
        "s2": 33.2,
        "s3": 31.2,
        "ms1": "111",
        "ms2": "111",
        "ms3": "111",
        "life": 1 if lap > 1 else "None",
        "pos": 1,
        "status": "1",
        "pb": "None" if lap == 1 else True,
        "sesT": 3500.0 + lap * 92.5,
        "drv": drv,
        "dNum": "1" if drv == "VER" else "44",
        "pout": "None",
        "pin": "None",
        "s1T": "None" if lap == 1 else 3528.1,
        "s2T": 3561.3,
        "s3T": 3592.5,
        "vi1": 300.0,
        "vi2": 290.0,
        "vfl": "None",
        "vst": 310.0,
        "fresh": True,
        "team": "Red Bull Racing" if drv == "VER" else "Ferrari",
        "lST": 3407.5 + lap * 92.5,
        "lSD": "2025-03-16T05:03:00.000000000",
        "del": False,
        "delR": "None",
        "ff1G": lap == 1,
        "iacc": lap > 1,
        "wT": wt,
        "wAT": 24.5,
        "wH": 50.0,
        "wP": 1012.0,
        "wR": False,
        "wTT": 38.0,
        "wWD": 180,
        "wWS": 2.1,
    }


def _to_columnar(rows: list[dict]) -> dict[str, list]:
    keys = list(rows[0].keys())
    return {k: [r[k] for r in rows] for k in keys}


def test_json_format_adapters() -> None:
    rows = [{"lap": 1, "time": 90.1}, {"lap": 2, "time": 89.8}]
    col = {"lap": [1, 2], "time": [90.1, 89.8]}

    df_list = parse_list_or_columnar_json(rows)
    df_col = parse_columnar_json(col)
    assert len(df_list) == 2 and len(df_col) == 2
    assert list(df_list["lap"]) == [1, 2]
    assert list(df_col["time"]) == [90.1, 89.8]

    with pytest.raises(ValueError):
        parse_columnar_json({"lap": [1, 2], "time": [90.1]})

    drv_2key = parse_drivers_json({"drivers": [{"driver": "VER", "team": "Red Bull Racing"}]})
    assert drv_2key.loc[0, "driver_code"] == "VER"
    assert pd.isna(drv_2key.loc[0, "driver_number_meta"])


def test_timing_conversions_and_missing_values() -> None:
    assert clean_missing_value("None") is None
    assert format_utc_iso("2024-03-02T15:03:45.123000000") == "2024-03-02T15:03:45.123000Z"
    assert session_seconds_to_utc("2024-03-02T14:00:00Z", 3661.5) == "2024-03-02T15:01:01.500000Z"


def test_normalize_race_supports_per_driver_and_session_without_dropping_rows(tmp_path: Path) -> None:
    config = load_schema_config(Path("configs/schema_mapping.json"))

    # Build synthetic 2025 per-driver race (no session_laptimes.json or session_info.json)
    race_dir = tmp_path / "Bahrain Grand Prix" / "Race"
    (race_dir / "VER").mkdir(parents=True)
    (race_dir / "HAM").mkdir(parents=True)

    ver_rows = [_minimal_lap_row("VER", 1, wt=3700.0), _minimal_lap_row("VER", 2, wt=3500.0)]
    ham_rows = [_minimal_lap_row("HAM", 1, wt=3500.0)]
    (race_dir / "VER" / "laptimes.json").write_text(json.dumps(_to_columnar(ver_rows)), encoding="utf-8")
    (race_dir / "HAM" / "laptimes.json").write_text(json.dumps(_to_columnar(ham_rows)), encoding="utf-8")

    (race_dir / "weather.json").write_text(
        json.dumps(
            {
                "wT": [10.0, 70.0],
                "wAT": [24.0, 24.2],
                "wH": [50.0, 49.0],
                "wP": [1012.0, 1012.1],
                "wR": [False, False],
                "wTT": [37.0, 37.5],
                "wWD": [180, 185],
                "wWS": [2.0, 2.2],
            }
        ),
        encoding="utf-8",
    )
    (race_dir / "rcm.json").write_text(
        json.dumps(
            {
                "time": ["2025-03-16T04:50:00.000000000"],
                "cat": ["Flag"],
                "msg": ["GREEN LIGHT - PIT EXIT OPEN"],
                "status": ["None"],
                "flag": ["GREEN"],
                "scope": ["Track"],
                "sector": ["None"],
                "dNum": ["None"],
                "lap": ["None"],
            }
        ),
        encoding="utf-8",
    )
    (race_dir / "drivers.json").write_text(
        json.dumps(
            {
                "drivers": [
                    {"driver": "VER", "team": "Red Bull Racing"},
                    {"driver": "HAM", "team": "Ferrari"},
                ]
            }
        ),
        encoding="utf-8",
    )

    _, fmt, _ = load_race_laps_adapter(race_dir)
    assert fmt == "per_driver_laptimes"

    laps_df, weather_df, rcm_df, ts_df, stats = normalize_race_laps(
        season=2025,
        race_name="Bahrain Grand Prix",
        race_path=race_dir,
        config=config,
    )
    assert stats.input_lap_rows == 3
    assert stats.output_lap_rows == 3
    assert stats.circuit_id == "sakhir"
    assert stats.duplicate_lap_keys == 0
    assert stats.weather_after_lap_end_count == 1  # VER lap 1 wt=3700 > sesT=3592.5
    assert ts_df is None
    assert len(weather_df) == 2
    assert len(rcm_df) == 1
    assert pd.isna(rcm_df.loc[0, "lap_number"])
    assert pd.isna(laps_df.loc[laps_df["lap_number"] == 1, "stint_number"]).all()


def test_holdout_2026_requires_authorization_and_uses_holdout_path(tmp_path: Path) -> None:
    config = load_schema_config(Path("configs/schema_mapping.json"))
    with pytest.raises(ValueError, match="2026"):
        normalize_season("2026", config)
    config["holdout_dir"] = str(tmp_path / "holdout")
    with pytest.raises(FileNotFoundError, match="Raw season directory"):
        normalize_season("2026", config, authorize_holdout=True)


def test_parse_session_info_json_extracts_track_status() -> None:
    payload = {
        "t0_date": "2023-03-05T14:00:00.000",
        "session_start_time": 3600.0,
        "total_laps": 57,
        "track_status": {"Time": [10.0, 50.0], "Status": ["1", "4"], "Message": ["AllClear", "SCDeployed"]},
        "session_status": {"Time": [3600.0], "Status": ["Started"]},
        "session_info": {"Meeting": {"Name": "Bahrain Grand Prix", "Circuit": {"Key": 63, "ShortName": "Sakhir"}}},
    }
    parsed = parse_session_info_json(payload)
    assert parsed["t0_date_utc"] == "2023-03-05T14:00:00Z"
    assert parsed["circuit_short_name"] == "Sakhir"
    assert len(parsed["track_status_df"]) == 2
