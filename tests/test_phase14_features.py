import pytest
import pandas as pd

from src.data.build_features import recompute_event_pace_features
from experiments.run_phase13 import _assign_event_predictions
from experiments.run_phase14 import _choose_weight


def test_last_pre_stop_lap_perturbation_updates_previous_mean_by_one_third():
    event = {
        "previous_lap_1": 90.0,
        "previous_lap_2": 90.2,
        "previous_lap_3": 89.9,
    }
    clean_laps = [
        {"lap_time_seconds": 89.9},
        {"lap_time_seconds": 90.0},
    ]
    baseline = recompute_event_pace_features(event, clean_laps, 91.0)

    perturbed_event = dict(event, previous_lap_3=event["previous_lap_3"] + 0.5)
    perturbed_laps = [
        {"lap_time_seconds": 90.4},
        {"lap_time_seconds": 90.0},
    ]
    perturbed = recompute_event_pace_features(perturbed_event, perturbed_laps, 91.0)

    assert perturbed["previous_mean_pace"] - baseline["previous_mean_pace"] == pytest.approx(
        0.5 / 3.0,
        abs=1e-14,
    )
    assert perturbed["stint_best_clean_lap"] == 90.0
    assert perturbed["out_lap_vs_prev_mean_s"] - baseline["out_lap_vs_prev_mean_s"] == pytest.approx(
        -0.5 / 3.0,
        abs=1e-14,
    )


def test_phase13_prediction_assignment_uses_event_ids_not_array_order():
    frame = pd.DataFrame({"event_id": ["event-b", "event-a"]})

    _assign_event_predictions(
        frame,
        ["event-a", "event-b"],
        [1.25, -0.75],
        "prediction",
    )

    assert frame["prediction"].tolist() == [-0.75, 1.25]


def test_blend_validation_tie_uses_smallest_weight_within_half_centisecond():
    _, chosen = _choose_weight(
        y=[0.0],
        ridge=[0.01],
        sequence=[-0.01],
    )

    assert chosen == 0.3
