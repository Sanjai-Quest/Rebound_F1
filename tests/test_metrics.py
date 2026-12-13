import numpy as np

from src.models.metrics import (
    mae,
    median_ae,
    paired_race_bootstrap_diff,
    rmse,
    within,
    race_bootstrap_ci,
)


def test_perfect_predictions():
    y = np.array([1.0, -2.0, 3.0])
    assert mae(y, y) == 0.0
    assert rmse(y, y) == 0.0
    assert median_ae(y, y) == 0.0


def test_hand_computed_mae_rmse_and_within():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    p = np.array([1.5, 1.0, 4.0, 2.0])
    assert mae(y, p) == 1.125
    assert np.isclose(rmse(y, p), np.sqrt(1.5625))
    assert within(y, p, 0.5) == 0.25


def test_bootstrap_seed_repeats_and_changes():
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0])
    p = np.array([0.1, 1.2, 4.0, 6.0, 4.2, 5.1, 8.0, 12.0])
    races = np.array(["a", "a", "b", "b", "c", "c", "d", "d"])
    first = race_bootstrap_ci(y, p, races, n=300, seed=7)
    again = race_bootstrap_ci(y, p, races, n=300, seed=7)
    other = race_bootstrap_ci(y, p, races, n=300, seed=8)
    assert first == again
    assert first != other


def test_bootstrap_resamples_races_not_events():
    races = np.array(["wide"] * 10 + ["even"] * 10)
    y = np.arange(20, dtype=float)
    wide_errors = np.array([0.0] * 10 + [0.0] * 10)
    wide_errors[:10] = 5.0
    even_errors = np.array([1.0] * 20)
    wide_ci = race_bootstrap_ci(y, y - wide_errors, races, n=1000, seed=11)
    even_ci = race_bootstrap_ci(y, y - even_errors, races, n=1000, seed=11)
    assert wide_ci[1] - wide_ci[0] > even_ci[1] - even_ci[0]


def test_paired_bootstrap_identical_predictions_has_zero_interval():
    y = np.array([0.0, 1.0, 2.0, 3.0])
    prediction = np.array([0.1, 0.9, 1.8, 3.2])
    races = np.array(["a", "a", "b", "b"])
    result = paired_race_bootstrap_diff(y, prediction, prediction, races)
    assert result == (0.0, 0.0, 0.0, 0.0)


def test_paired_bootstrap_detects_strictly_better_model():
    y = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    p_a = y + np.array([0.1, -0.1, 0.2, -0.2, 0.1, -0.1])
    p_b = y + np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    races = np.array(["a", "a", "b", "b", "c", "c"])
    mean_diff, low, high, share = paired_race_bootstrap_diff(y, p_a, p_b, races)
    assert mean_diff < 0
    assert high < 0
    assert share == 1.0


def test_paired_bootstrap_is_reproducible():
    y = np.arange(8, dtype=float)
    p_a = y + np.array([0.1, 0.4, 0.8, 1.0, 0.2, 0.5, 0.7, 0.9])
    p_b = y + np.array([0.5, 0.2, 0.9, 0.6, 0.8, 0.1, 0.4, 1.1])
    races = np.repeat(["a", "b", "c", "d"], 2)
    first = paired_race_bootstrap_diff(y, p_a, p_b, races, n=250, seed=12)
    again = paired_race_bootstrap_diff(y, p_a, p_b, races, n=250, seed=12)
    assert first == again
