"""Tests for REBOUND's canonical lap-quality layer."""

from __future__ import annotations

import pandas as pd
import pytest

from src.data.clean import clean_laps_dataframe, process_season


def _lap(
    lap_number: int,
    *,
    driver_id: str = "VER",
    stint_number: int = 1,
    lap_end_time: float = 100.0,
    status: str = "1",
    pit_in_time: float | None = None,
    pit_out_time: float | None = None,
) -> dict:
    return {
        "season": 2023,
        "race_id": "2023_test_gp",
        "driver_id": driver_id,
        "lap_number": lap_number,
        "stint_number": stint_number,
        "lap_time_seconds": 90.0,
        "lap_end_time": lap_end_time,
        "pit_in_time": pit_in_time,
        "pit_out_time": pit_out_time,
        "track_status": status,
        "lap_deleted": False,
        "timing_is_accurate": True,
        "is_fastf1_generated": False,
        "tyre_compound": "MEDIUM",
        "rainfall": False,
        "weather_sample_time": lap_end_time - 1,
    }


def _weather(*times: float, rainfall: bool = False) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "season": [2023] * len(times),
            "race_id": ["2023_test_gp"] * len(times),
            "weather_time_seconds": list(times),
            "rainfall": [rainfall] * len(times),
            "track_temperature": [30.0 + index for index in range(len(times))],
            "air_temperature": [20.0 + index for index in range(len(times))],
            "humidity": [40.0 + index for index in range(len(times))],
        }
    )


def test_cleaning_preserves_rows_and_resets_stint_lap_index() -> None:
    rows = [
        _lap(1, lap_end_time=90.0),
        _lap(2, lap_end_time=180.0),
        _lap(3, stint_number=2, lap_end_time=270.0),
    ]
    cleaned = clean_laps_dataframe(pd.DataFrame(rows), _weather(50.0))

    assert len(cleaned) == len(rows)
    assert cleaned["stint_lap_index"].tolist() == [1, 2, 1]


def test_track_status_flags_parse_codes_without_reclassifying_green_status() -> None:
    statuses = ["1", "12", "124", "4", "671"]
    rows = [_lap(index + 2, status=status, lap_end_time=100.0 + index) for index, status in enumerate(statuses)]
    cleaned = clean_laps_dataframe(pd.DataFrame(rows), _weather(0.0))

    assert cleaned["track_status_raw"].tolist() == statuses
    assert cleaned["has_yellow"].tolist() == [False, True, True, False, False]
    assert cleaned["has_sc_or_vsc"].tolist() == [False, False, True, True, True]
    assert cleaned["has_red"].tolist() == [False, False, False, False, False]
    assert cleaned["is_clean_racing_lap"].tolist() == [True, False, False, False, False]


def test_backward_weather_join_never_uses_a_later_sample() -> None:
    laps = pd.DataFrame([_lap(2, lap_end_time=20.0), _lap(3, lap_end_time=40.0)])
    weather = _weather(10.0, 30.0)
    weather["rainfall"] = [False, True]
    weather["track_temperature"] = [25.0, 99.0]
    cleaned = clean_laps_dataframe(laps, weather)

    assert bool(cleaned.loc[0, "rainfall_asof"]) is False
    assert cleaned.loc[0, "track_temp_asof"] == 25.0
    assert bool(cleaned.loc[1, "rainfall_asof"]) is True
    assert cleaned.loc[1, "track_temp_asof"] == 99.0
    assert cleaned["rainfall_source"].tolist() == ["asof_weather", "asof_weather"]


def test_gap_ahead_uses_only_strictly_earlier_crossings() -> None:
    laps = pd.DataFrame(
        [
            _lap(2, driver_id="VER", lap_end_time=100.0),
            _lap(2, driver_id="HAM", lap_end_time=105.0),
            _lap(2, driver_id="LEC", lap_end_time=110.0),
        ]
    )
    cleaned = clean_laps_dataframe(laps, _weather(0.0))

    assert pd.isna(cleaned.loc[0, "gap_ahead_on_track_s"])
    assert cleaned.loc[1, "gap_ahead_on_track_s"] == 5.0
    assert cleaned.loc[2, "gap_ahead_on_track_s"] == 5.0


def test_pit_laps_and_lap_one_are_not_clean_racing_laps() -> None:
    laps = pd.DataFrame(
        [
            _lap(1, lap_end_time=90.0),
            _lap(2, lap_end_time=180.0, pit_in_time=175.0),
            _lap(3, lap_end_time=270.0, pit_out_time=181.0),
        ]
    )
    cleaned = clean_laps_dataframe(laps, _weather(0.0))

    assert cleaned["is_clean_racing_lap"].tolist() == [False, False, False]
    assert cleaned["clean_fail_reason"].tolist() == [
        "lap_1",
        "pit_in_lap",
        "pit_out_lap",
    ]


def test_unavailable_rainfall_is_unknown_and_not_clean() -> None:
    lap = _lap(2, lap_end_time=20.0)
    cleaned = clean_laps_dataframe(pd.DataFrame([lap]), _weather(30.0))

    assert cleaned.loc[0, "rainfall_source"] == "unknown"
    assert not bool(cleaned.loc[0, "is_clean_racing_lap"])
    assert cleaned.loc[0, "clean_fail_reason"] == "rainfall_unknown"


def test_clean_failure_reason_uses_structural_rule_priority() -> None:
    lap_one = _lap(
        1,
        lap_end_time=90.0,
        pit_in_time=85.0,
        pit_out_time=86.0,
    )
    lap_one.update(
        {
            "lap_deleted": True,
            "is_fastf1_generated": True,
            "timing_is_accurate": False,
            "track_status": "4",
            "tyre_compound": "INTERMEDIATE",
        }
    )
    pit_stop = _lap(2, lap_end_time=180.0, pit_in_time=175.0, pit_out_time=176.0)
    pit_stop.update(
        {
            "lap_deleted": True,
            "is_fastf1_generated": True,
            "timing_is_accurate": False,
            "track_status": "4",
            "tyre_compound": "INTERMEDIATE",
        }
    )
    cleaned = clean_laps_dataframe(pd.DataFrame([lap_one, pit_stop]), _weather(0.0, rainfall=True))

    assert cleaned["clean_fail_reason"].tolist() == ["lap_1", "pit_in_lap"]


def test_2026_cleaning_requires_authorization(tmp_path) -> None:
    with pytest.raises(ValueError, match="2026"):
        process_season("2026", tmp_path, tmp_path)
    with pytest.raises(FileNotFoundError, match="Normalized lap table"):
        process_season("2026", tmp_path, tmp_path, authorize_holdout=True)
