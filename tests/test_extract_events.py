"""Automated unit tests for REBOUND Phase 05 pit-stop event extraction."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.extract_events import (
    EVENT_COLUMNS,
    _race_context_values,
    extract_events_from_dataframe,
    process_season,
)
from src.data.clean import clean_laps_dataframe


def _lap(
    lap_number: int,
    lap_time: float | None = 90.0,
    stint: int = 1,
    compound: str = "MEDIUM",
    age: int | None = None,
    fresh: bool = True,
    pin: float | None = None,
    pout: float | None = None,
    status: str = "1",
    accurate: bool = True,
    deleted: bool = False,
    ff1g: bool = False,
    rainfall: bool = False,
    driver_id: str = "VER",
    season: int = 2023,
    race_id: str = "2023_bahrain_grand_prix",
    race_name: str = "Bahrain Grand Prix",
) -> dict:
    start_s = 3600.0 + (lap_number - 1) * 90.0
    end_s = start_s + (lap_time if lap_time is not None else 90.0)
    return {
        "season": season,
        "race_id": race_id,
        "race_name": race_name,
        "circuit_id": "sakhir",
        "driver_id": driver_id,
        "driver_code": driver_id,
        "team": "Red Bull Racing",
        "lap_number": lap_number,
        "lap_time_seconds": lap_time,
        "sector_1_seconds": 30.0,
        "sector_2_seconds": 30.0,
        "sector_3_seconds": 30.0,
        "stint_number": stint,
        "tyre_compound": compound,
        "tyre_age_laps": age if age is not None else lap_number,
        "fresh_tyre": fresh,
        "pit_in_time": pin,
        "pit_out_time": pout,
        "lap_start_time": start_s,
        "lap_end_time": end_s,
        "track_status": status,
        "timing_is_accurate": accurate,
        "track_temperature": 35.0,
        "air_temperature": 25.0,
        "humidity": 45.0,
        "rainfall": rainfall,
        "wind_speed": 2.0,
        "wind_direction": 180,
        "pressure": 1012.0,
        "driver_number": "1",
        "lap_start_utc": "2023-03-05T15:00:00.000000Z",
        "weather_sample_time": start_s + 10.0,
        "sector_1_session_time": start_s + 30.0,
        "sector_2_session_time": start_s + 60.0,
        "sector_3_session_time": end_s,
        "position": 1,
        "is_personal_best": False,
        "lap_deleted": deleted,
        "lap_deleted_reason": None,
        "is_fastf1_generated": ff1g,
        "source_format": "combined_session_laptimes",
        "source_file": "synthetic.json",
    }


def _standard_stint_fixture() -> list[dict]:
    """Build the prompt's synthetic example (Laps 14..21, Pit-in 18, Out-lap 19)."""
    return [
        _lap(14, 94.00, stint=1, compound="MEDIUM", age=14),
        _lap(15, 94.20, stint=1, compound="MEDIUM", age=15),
        _lap(16, 94.50, stint=1, compound="MEDIUM", age=16),
        _lap(17, 94.80, stint=1, compound="MEDIUM", age=17),
        _lap(18, 97.50, stint=1, compound="MEDIUM", age=18, pin=5210.0, accurate=False),
        _lap(19, 112.0, stint=2, compound="HARD", age=1, fresh=True, pout=5232.0, accurate=False),
        _lap(20, 93.60, stint=2, compound="HARD", age=2, fresh=True),
        _lap(21, 93.20, stint=2, compound="HARD", age=3, fresh=True),
    ]


def _extract(rows: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    empty_weather = pd.DataFrame(
        columns=["season", "race_id", "weather_time_seconds", "rainfall"]
    )
    canonical = clean_laps_dataframe(pd.DataFrame(rows), empty_weather)
    return extract_events_from_dataframe(canonical)


def test_normal_tyre_replacement_and_target_calculation() -> None:
    elig, rej, prov = _extract(_standard_stint_fixture())

    assert len(elig) == 1
    assert len(rej) == 0
    assert len(prov) == 1
    assert list(elig.columns) == list(EVENT_COLUMNS)

    row = elig.iloc[0]
    assert bool(row["prediction_eligible"]) is True
    assert bool(row["target_evaluable"]) is True
    assert row["pit_in_lap"] == 18
    assert row["pit_out_lap"] == 19
    assert row["old_compound"] == "MEDIUM"
    assert row["new_compound"] == "HARD"
    assert row["old_tyre_age"] == 18
    assert row["replacement_tyre_age"] == 1
    assert row["previous_lap_1"] == pytest.approx(94.20)
    assert row["previous_lap_2"] == pytest.approx(94.50)
    assert row["previous_lap_3"] == pytest.approx(94.80)
    assert row["previous_mean_pace"] == pytest.approx(94.50)
    assert row["stint_best_clean_lap"] == pytest.approx(94.00)
    assert row["stint_loss_s"] == pytest.approx(0.50)
    assert row["old_stint_clean_laps"] == 4
    assert row["race_ctx_n"] == 0
    assert pd.isna(row["race_ctx_median_delta"])
    assert bool(row["pit_window_yellow"]) is False
    assert row["future_lap_1"] == pytest.approx(93.60)
    assert row["future_lap_2"] == pytest.approx(93.20)
    assert row["future_mean_pace"] == pytest.approx(93.40)
    assert row["target_pace_delta"] == pytest.approx(-1.10)
    assert row["rejection_reason"] == ""
    assert row["prediction_timestamp"].endswith("Z")


def test_same_compound_replacement_vs_unverified_no_change() -> None:
    # Genuine fresh same-compound replacement (MEDIUM -> fresh MEDIUM)
    rows_fresh = _standard_stint_fixture()
    for r in rows_fresh[5:]:
        r["tyre_compound"] = "MEDIUM"
    elig1, rej1, _ = _extract(rows_fresh)
    assert len(elig1) == 1 and bool(elig1.iloc[0]["same_compound"]) is True

    # Unverified same-compound stop (not fresh and age incremented by +1 across pit)
    rows_nochg = _standard_stint_fixture()
    for idx, r in enumerate(rows_nochg[5:]):
        r["tyre_compound"] = "MEDIUM"
        r["fresh_tyre"] = False
        r["tyre_age_laps"] = 19 + idx
    elig2, rej2, prov2 = _extract(rows_nochg)
    assert len(elig2) == 0
    assert len(rej2) == 1
    assert rej2.iloc[0]["rejection_reason"] == "unverified_tyre_change"
    assert bool(prov2.iloc[0]["verified_tyre_replacement"]) is False


def test_multiple_pit_stops_by_one_driver_and_unique_event_ids() -> None:
    stint1 = [
        _lap(10, 94.0, stint=1, compound="SOFT", age=10),
        _lap(11, 94.2, stint=1, compound="SOFT", age=11),
        _lap(12, 94.4, stint=1, compound="SOFT", age=12),
        _lap(13, 97.0, stint=1, compound="SOFT", age=13, pin=4800.0, accurate=False),
        _lap(14, 110.0, stint=2, compound="MEDIUM", age=1, pout=4822.0, accurate=False),
        _lap(15, 93.0, stint=2, compound="MEDIUM", age=2),
        _lap(16, 92.8, stint=2, compound="MEDIUM", age=3),
    ]
    stint2 = [
        _lap(30, 93.4, stint=2, compound="MEDIUM", age=17),
        _lap(31, 93.6, stint=2, compound="MEDIUM", age=18),
        _lap(32, 93.8, stint=2, compound="MEDIUM", age=19),
        _lap(33, 96.5, stint=2, compound="MEDIUM", age=20, pin=6600.0, accurate=False),
        _lap(34, 109.5, stint=3, compound="HARD", age=1, pout=6622.0, accurate=False),
        _lap(35, 92.5, stint=3, compound="HARD", age=2),
        _lap(36, 92.3, stint=3, compound="HARD", age=3),
    ]
    elig, rej, prov = _extract(stint1 + stint2)
    assert len(elig) == 2 and len(rej) == 0
    assert elig["event_id"].nunique() == 2
    assert prov["event_id"].nunique() == 2


def test_missing_pre_pit_and_missing_post_pit_laps() -> None:
    # Missing pre-pit lap (pit on lap 3 -> only laps 1,2 before pit_in)
    early_pit = [
        _lap(1, 96.0, stint=1, compound="SOFT", age=1, accurate=False),
        _lap(2, 93.0, stint=1, compound="SOFT", age=2),
        _lap(3, 95.0, stint=1, compound="SOFT", age=3, pin=3900.0, accurate=False),
        _lap(4, 110.0, stint=2, compound="HARD", age=1, pout=3922.0, accurate=False),
        _lap(5, 92.5, stint=2, compound="HARD", age=2),
        _lap(6, 92.4, stint=2, compound="HARD", age=3),
    ]
    elig_e, rej_e, _ = _extract(early_pit)
    assert len(elig_e) == 0
    assert rej_e.iloc[0]["rejection_reason"] == "missing_pre_pit_lap"

    # Missing post-pit lap (driver retires after future_lap_1) -> prediction_eligible=True, target_evaluable=False
    retire_post = _standard_stint_fixture()[:-1]  # drops lap 21
    elig_r, rej_r, _ = _extract(retire_post)
    assert len(elig_r) == 1 and len(rej_r) == 0
    assert bool(elig_r.iloc[0]["prediction_eligible"]) is True
    assert bool(elig_r.iloc[0]["target_evaluable"]) is False
    assert np.isnan(elig_r.iloc[0]["target_pace_delta"])
    assert elig_r.iloc[0]["rejection_reason"] == "future_driver_retirement_or_missing_lap"


def test_invalid_timing_wet_weather_and_safety_car_rejections() -> None:
    # Invalid pre-pit timing (deleted lap)
    del_rows = _standard_stint_fixture()
    del_rows[2]["lap_deleted"] = True
    _, rej_del, _ = _extract(del_rows)
    assert rej_del.iloc[0]["rejection_reason"] == "invalid_pre_pit_timing:deleted_lap"

    # Wet weather compound
    wet_rows = _standard_stint_fixture()
    wet_rows[5]["tyre_compound"] = "INTERMEDIATE"
    _, rej_wet, _ = _extract(wet_rows)
    assert rej_wet.iloc[0]["rejection_reason"] == "wet_weather_compound"

    # Rainfall on out-lap
    rain_rows = _standard_stint_fixture()
    rain_rows[5]["rainfall"] = True
    _, rej_rain, _ = _extract(rain_rows)
    assert rej_rain.iloc[0]["rejection_reason"] == "wet_weather"

    # Safety car on pit-in lap
    sc_rows = _standard_stint_fixture()
    sc_rows[4]["track_status"] = "14"
    _, rej_sc, _ = _extract(sc_rows)
    assert rej_sc.iloc[0]["rejection_reason"] == "safety_car_or_vsc"


def test_yellow_on_outlap_is_allowed_but_pre_pit_yellow_is_not() -> None:
    outlap_yellow = _standard_stint_fixture()
    outlap_yellow[5]["track_status"] = "12"
    eligible, rejected, _ = _extract(outlap_yellow)
    assert len(eligible) == 1 and len(rejected) == 0
    assert bool(eligible.iloc[0]["pit_window_yellow"]) is True

    pre_lap_2_yellow = _standard_stint_fixture()
    pre_lap_2_yellow[1]["track_status"] = "12"
    eligible, rejected, _ = _extract(pre_lap_2_yellow)
    assert len(eligible) == 0 and len(rejected) == 1
    assert rejected.iloc[0]["rejection_reason"] == "yellow_or_red_flag"

    inlap_vsc = _standard_stint_fixture()
    inlap_vsc[4]["track_status"] = "6"
    eligible, rejected, _ = _extract(inlap_vsc)
    assert len(eligible) == 0 and len(rejected) == 1
    assert rejected.iloc[0]["rejection_reason"] == "safety_car_or_vsc"


def test_future_incident_preserves_prediction_eligibility_without_bias() -> None:
    fut_sc = _standard_stint_fixture()
    fut_sc[7]["track_status"] = "4"  # Safety car on lap 21 (future_lap_2)
    elig, rej, _ = _extract(fut_sc)
    assert len(elig) == 1 and len(rej) == 0
    row = elig.iloc[0]
    assert bool(row["prediction_eligible"]) is True
    assert bool(row["target_evaluable"]) is False
    assert row["rejection_reason"] == "future_safety_car_or_vsc"
    assert pd.isna(row["future_mean_pace"])
    assert pd.isna(row["target_pace_delta"])


def test_incorrect_stint_progression_rejected() -> None:
    bad_stint = _standard_stint_fixture()
    for r in bad_stint[5:]:
        r["stint_number"] = 3  # jumped from 1 -> 3
    elig, rej, _ = _extract(bad_stint)
    assert len(elig) == 0 and len(rej) == 1
    assert rej.iloc[0]["rejection_reason"] == "incorrect_stint_progression"


def test_holdout_2026_requires_authorization(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="2026"):
        process_season("2026", tmp_path, tmp_path)
    with pytest.raises(FileNotFoundError, match="Canonical lap table"):
        process_season("2026", tmp_path, tmp_path, authorize_holdout=True)


def test_race_context_excludes_an_event_whose_second_lap_finishes_later() -> None:
    current = {
        "event_id": "current",
        "season": 2023,
        "race_id": "2023_test_gp",
        "prediction_session_time": 300.0,
    }
    prior = {
        "event_id": "prior",
        "season": 2023,
        "race_id": "2023_test_gp",
        "target_evaluable": True,
        "target_pace_delta": -0.8,
        "_future_lap_2_end_time": 299.0,
    }
    finishes_after_prediction = {
        "event_id": "too_late",
        "season": 2023,
        "race_id": "2023_test_gp",
        "target_evaluable": True,
        "target_pace_delta": -1.2,
        "_future_lap_2_end_time": 301.0,
    }

    count, median_delta = _race_context_values(
        current,
        [current, prior, finishes_after_prediction],
    )

    assert count == 1
    assert median_delta == pytest.approx(-0.8)
