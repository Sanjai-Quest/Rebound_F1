import numpy as np
import pandas as pd

from src.models.ridge import HuberRidgeRegressor, RidgePreprocessor, RidgeRegressor


def test_zero_penalty_matches_least_squares_on_well_conditioned_data():
    X = pd.DataFrame({
        "x1": np.linspace(-2.0, 2.0, 30),
        "x2": np.sin(np.linspace(-2.0, 2.0, 30)),
    })
    y = 1.5 + 2.0 * X["x1"].to_numpy() - 0.7 * X["x2"].to_numpy()
    model = RidgeRegressor(alpha=1e-12).fit(X, y)
    design = np.column_stack([np.ones(len(X)), model.preprocessor.transform(X)])
    expected = np.linalg.lstsq(design, y, rcond=None)[0]
    np.testing.assert_allclose(model.coef_, expected, atol=1e-8, rtol=1e-8)


def test_preprocessing_is_fitted_from_training_rows_only():
    train = pd.DataFrame({
        "varying": [1.0, 2.0, 3.0, 4.0],
        "missing": [10.0, np.nan, 30.0, 40.0],
        "constant": [5.0, 5.0, 5.0, 5.0],
        "all_missing": [np.nan] * 4,
    })
    preprocessor = RidgePreprocessor().fit(train)
    means = preprocessor.means_.copy()
    stds = preprocessor.stds_.copy()
    medians = preprocessor.medians_.copy()
    eval_a = pd.DataFrame({
        "varying": [1000.0],
        "missing": [np.nan],
        "constant": [-50.0],
        "all_missing": [1.0],
    })
    eval_b = pd.DataFrame({
        "varying": [-1000.0],
        "missing": [9000.0],
        "constant": [700.0],
        "all_missing": [np.nan],
    })
    preprocessor.transform(eval_a)
    preprocessor.transform(eval_b)
    pd.testing.assert_series_equal(preprocessor.means_, means)
    pd.testing.assert_series_equal(preprocessor.stds_, stds)
    pd.testing.assert_series_equal(preprocessor.medians_, medians)
    assert preprocessor.dropped_features_ == ["constant", "all_missing"]


def test_missing_indicators_only_for_training_missingness():
    X = pd.DataFrame({
        "has_missing": [1.0, np.nan, 3.0, 4.0],
        "complete": [2.0, 3.0, 4.0, 5.0],
        "all_nan": [np.nan] * 4,
    })
    preprocessor = RidgePreprocessor().fit(X)
    assert preprocessor.indicator_features_ == ["has_missing"]
    assert preprocessor.output_features_ == ["has_missing", "complete", "has_missing__missing"]


def test_huber_large_delta_matches_plain_ridge():
    X = pd.DataFrame({
        "x1": np.linspace(-1.0, 1.0, 20),
        "x2": np.cos(np.linspace(-1.0, 1.0, 20)),
    })
    y = 0.5 + 1.1 * X["x1"].to_numpy() - 0.3 * X["x2"].to_numpy()
    plain = RidgeRegressor(alpha=0.7).fit(X, y)
    huber = HuberRidgeRegressor(alpha=0.7, delta=1e9).fit(X, y)
    np.testing.assert_allclose(huber.coef_, plain.coef_, atol=1e-10, rtol=1e-10)
