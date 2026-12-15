import hashlib
import subprocess

import numpy as np
import pandas as pd
import pytest

from experiments.run_phase17 import (
    calibration_slope,
    nested_race_subsets,
    race_row_mask,
    _read_example_context,
    select_example_stops,
    verify_committed_predictions,
)


def test_example_stop_selection_is_deterministic_unique_and_uses_next_candidate():
    actual = np.array([-3.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0])
    huber = actual + np.arange(7, dtype=float)
    rnn = huber.copy()
    rnn[5] += 10.0
    frame = pd.DataFrame({
        "event_id": [f"event_{index}" for index in range(7)],
        "race_id": [
            "2025_alpha",
            "2025_monaco",
            "2025_beta",
            "2025_gamma",
            "2025_delta",
            "2025_epsilon",
            "2025_monaco",
        ],
        "driver_id": [f"D{index}" for index in range(7)],
        "target_pace_delta": actual,
        "huber_ridge": huber,
        "rnn_variant": rnn,
    })

    selected = select_example_stops(frame)
    reversed_selected = select_example_stops(frame.iloc[::-1].reset_index(drop=True))

    assert selected["event_id"].tolist() == [
        "event_3",
        "event_6",
        "event_5",
        "event_0",
        "event_4",
        "event_1",
    ]
    assert selected["event_id"].is_unique
    assert selected[["event_id", "selection_rule"]].equals(
        reversed_selected[["event_id", "selection_rule"]]
    )


def test_calibration_slope_matches_intercept_including_linear_case():
    prediction = np.array([-2.0, -1.0, 0.0, 1.0, 2.0])
    actual = 3.0 + 2.0 * prediction

    assert calibration_slope(actual, prediction) == pytest.approx(2.0)
    assert np.isnan(calibration_slope(actual, np.full_like(prediction, -1.390667)))


def test_context_lookup_extracts_fields_only_for_selected_event_ids(tmp_path):
    context_path = tmp_path / "context.csv"
    context_path.write_text(
        "event_id,old_tyre_age,old_compound_ord,new_compound_ord,"
        "out_lap_vs_prev_mean_s,pit_in_lap,pit_window_yellow\n"
        "unselected,not-a-number,ignored,ignored,ignored,ignored,ignored\n"
        "selected,18,0,1,2.5,31,1\n",
        encoding="utf-8",
    )

    selected = _read_example_context(["selected"], context_path=context_path)

    assert selected["event_id"].tolist() == ["selected"]
    assert selected.loc[0, "old_tyre_age"] == 18
    assert selected.loc[0, "out_lap_vs_prev_mean_s"] == 2.5


def test_learning_curve_subsets_are_nested_race_level_and_seed_fixed():
    races = [f"race_{index:02d}" for index in range(22)]
    first = nested_race_subsets(races, seed=0)
    repeat = nested_race_subsets(races, seed=0)
    other_seed = nested_race_subsets(races, seed=1)

    assert first == repeat
    assert first != other_seed
    assert [len(first[fraction]) for fraction in (0.25, 0.5, 0.75, 1.0)] == [
        6,
        11,
        17,
        22,
    ]
    previous = set()
    for selected in first.values():
        current = set(selected)
        assert previous.issubset(current)
        previous = current

    index = pd.DataFrame({
        "race_id": [race for race in races for _ in range(3)],
        "row": list(range(len(races) * 3)),
    })
    mask = race_row_mask(index, first[0.5])
    selected_rows = index.loc[mask]
    assert set(selected_rows["race_id"]) == set(first[0.5])
    assert all(
        len(group) == 3
        for _, group in selected_rows.groupby("race_id", sort=False)
    )


def _git(path, *args):
    return subprocess.run(
        ["git", "-C", str(path), *args],
        check=True,
        capture_output=True,
        text=True,
    )


def test_prediction_hash_gate_rejects_modified_committed_csv(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(tmp_path, "init", str(repo))
    _git(repo, "config", "user.name", "Phase 17 tests")
    _git(repo, "config", "user.email", "phase17-tests@example.invalid")
    results = repo / "results"
    results.mkdir()
    predictions = results / "phase16_predictions_2025.csv"
    checksum = results / "phase16_predictions_2025.sha256"
    predictions.write_text("event_id,target_pace_delta\nfake,0.1\n", encoding="utf-8")
    original_digest = hashlib.sha256(predictions.read_bytes()).hexdigest()
    checksum.write_text(
        f"{original_digest}  phase16_predictions_2025.csv\n",
        encoding="ascii",
    )
    _git(repo, "add", "results/phase16_predictions_2025.csv", "results/phase16_predictions_2025.sha256")
    _git(repo, "commit", "-m", "Commit synthetic prediction fixture")

    predictions.write_text("event_id,target_pace_delta\nfake,0.2\n", encoding="utf-8")
    _git(repo, "add", "results/phase16_predictions_2025.csv")
    _git(repo, "commit", "-m", "Simulate changed prediction file")

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_committed_predictions(predictions, checksum, repo)
