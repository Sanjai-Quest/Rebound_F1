import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from app.build_app_data import (
    EXPECTED_ROWS,
    MODELS,
    ROOT,
    choose_featured_stops,
    derive_2024_blends,
    read_verified_predictions,
    verify_sha256,
    _reported_maes,
)
from app.what_if import apply_what_if_changes, at_real_values
from src.models.persistence import load_model


APP_DATA = ROOT / "app" / "data"


def test_prediction_hash_mismatch_is_rejected(tmp_path):
    source = tmp_path / "source.csv"
    source.write_text("changed", encoding="utf-8")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_sha256(source, "0" * 64)


@pytest.mark.parametrize("season", ["2024", "2025", "2026"])
def test_bundle_rows_and_predictions_match_verified_sources(season):
    source = read_verified_predictions(ROOT, season)
    if season == "2024":
        source, _ = derive_2024_blends(ROOT, source)
    bundled = pd.read_csv(APP_DATA / "stops.csv", dtype={"event_id": str})
    bundled = bundled.loc[bundled["season"].astype(str).eq(season)].set_index("event_id")
    source = source.set_index("event_id")
    assert len(bundled) == EXPECTED_ROWS[season]
    for slug, _, source_column in MODELS:
        column = f"v2_{source_column}" if season == "2026" else source_column
        actual = bundled[f"pred_{slug}_s_per_lap"].to_numpy(dtype=float)
        expected = source.loc[bundled.index, column].to_numpy(dtype=float)
        assert np.max(np.abs(actual - expected)) < 1e-12
    actual = bundled["actual_s_per_lap"].to_numpy(dtype=float)
    expected = source.loc[bundled.index, "target_pace_delta"].to_numpy(dtype=float)
    assert np.max(np.abs(actual - expected)) < 1e-12


def test_2024_derived_blends_match_phase14_maes_to_six_decimals():
    source = read_verified_predictions(ROOT, "2024")
    derived, metadata = derive_2024_blends(ROOT, source)
    for name in ("BL-E2", "BL-RNN"):
        assert metadata[name]["validated_mae_s_per_lap"] == (
            0.552401 if name == "BL-E2" else 0.563005
        )
        assert len(derived[name]) == EXPECTED_ROWS["2024"]


def test_bundle_summary_maes_match_the_final_report_to_three_decimals():
    summary = json.loads((APP_DATA / "summary.json").read_text(encoding="utf-8"))
    report = (ROOT / "reports" / "final_results.md").read_text(encoding="utf-8")
    for season in ("2024", "2025", "2026"):
        reported = _reported_maes(report, season)
        for slug, name, _ in MODELS:
            bundled = summary["seasons"][season]["models"][slug]["mae_s_per_lap"]
            assert f"{bundled:.3f}" == f"{reported[name]:.3f}"


def test_featured_stop_rules_are_deterministic_with_stable_ties():
    frame = pd.DataFrame(
        [
            {
                "season": "2025",
                "event_id": event_id,
                "actual_s_per_lap": actual,
                "pred_huber_ridge_s_per_lap": huber,
                "abs_error_huber_ridge_s_per_lap": abs(actual - huber),
                "pred_lstm_v4_s_per_lap": lstm,
            }
            for event_id, actual, huber, lstm in (
                ("b", -2.0, -1.9, -1.0),
                ("a", -2.0, -1.9, -1.0),
                ("c", -1.0, -0.5, -0.5),
            )
        ]
    )
    first = choose_featured_stops(frame, "2025")
    second = choose_featured_stops(frame, "2025")
    assert first == second
    assert {item["key"]: item["event_id"] for item in first} == {
        "spot_on": "a",
        "big_miss": "c",
        "lstm_disagreement": "a",
        "typical": "a",
    }


def test_frozen_huber_reproduces_every_bundled_2026_prediction():
    stops = pd.read_csv(APP_DATA / "stops.csv", dtype={"event_id": str})
    stops = stops.loc[stops["season"].astype(str).eq("2026")].set_index("event_id")
    features = pd.read_csv(APP_DATA / "what_if_features.csv", dtype={"event_id": str})
    features = features.set_index("event_id").loc[stops.index]
    model = load_model(ROOT / "models" / "final" / "HuberRidge")
    real_value_features = []
    for _, row in features.iterrows():
        event_features = row.to_frame().T
        values = at_real_values(event_features)
        real_value_features.append(
            apply_what_if_changes(
                event_features,
                old_tyre_age=int(values["old_tyre_age"]),
                new_compound=str(values["new_compound"]),
                track_temp=values["track_temp"],
            )
        )
    reproduced = model.predict(pd.concat(real_value_features, ignore_index=True)).astype(float)
    expected = stops["pred_huber_ridge_s_per_lap"].to_numpy(dtype=float)
    assert len(expected) == 254
    assert np.max(np.abs(reproduced - expected)) < 1e-9


def test_app_bundle_stays_under_five_megabytes():
    total = sum(path.stat().st_size for path in APP_DATA.iterdir() if path.is_file())
    assert total < 5 * 1024 * 1024
