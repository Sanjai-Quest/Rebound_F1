import numpy as np
import pandas as pd

from src.models.baselines import b0_zero, b1_median, b2_transition, b3_circuit_prior, b4_race_context


def test_b0_b1_and_nan_evaluation_target():
    train = pd.DataFrame({"target_pace_delta": [-1.0, -3.0, -2.0]})
    evaluate = pd.DataFrame({"target_pace_delta": [np.nan, np.nan]})
    assert b0_zero(train, evaluate).tolist() == [0.0, 0.0]
    assert b1_median(train, evaluate).tolist() == [-2.0, -2.0]


def test_b2_transition_fallback_below_ten():
    train = pd.DataFrame({
        "transition": ["M->H"] * 9 + ["H->M"] * 12,
        "target_pace_delta": [-1.0] * 9 + [-3.0] * 12,
    })
    evaluate = pd.DataFrame({
        "transition": ["M->H", "H->M", "missing"],
        "target_pace_delta": [np.nan, np.nan, np.nan],
    })
    predictions = b2_transition(train, evaluate)
    assert predictions.tolist() == [-3.0, -3.0, -3.0]


def test_b3_circuit_prior_fallback():
    train = pd.DataFrame({"target_pace_delta": [-1.0, -3.0]})
    evaluate = pd.DataFrame({
        "circuit_prior_median_delta": [0.5, np.nan],
        "target_pace_delta": [np.nan, np.nan],
    })
    predictions = b3_circuit_prior(train, evaluate)
    assert predictions.tolist() == [0.5, -2.0]


def test_b4_race_context_fallback():
    train = pd.DataFrame({"target_pace_delta": [-1.0, -3.0]})
    evaluate = pd.DataFrame({
        "race_ctx_median_delta": [-0.5, np.nan, -0.8],
        "race_ctx_n": [3, 5, 2],
        "target_pace_delta": [np.nan, np.nan, np.nan],
    })
    predictions = b4_race_context(train, evaluate)
    assert predictions.tolist() == [-0.5, -2.0, -2.0]
