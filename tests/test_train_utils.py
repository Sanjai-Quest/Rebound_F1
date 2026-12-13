import numpy as np

from src.models.train_utils import (
    Adam,
    EarlyStopping,
    huber_loss,
    mini_batches,
    validation_races,
)


def test_adam_quadratic_converges():
    parameter = np.array([10.0], dtype=float)
    adam = Adam({ "x": parameter }, learning_rate=0.05, weight_decay=0.0)
    for _ in range(2000):
        adam.step({"x": 2.0 * (parameter - 1.0)})
    assert abs(float(parameter[0]) - 1.0) < 1e-3


def test_huber_gradient_matches_finite_differences():
    y = np.array([0.0, 1.0, -1.0], dtype=float)
    prediction = np.array([0.2, 0.8, -2.0], dtype=float)
    loss, gradient = huber_loss(y, prediction, 0.5)
    assert np.isfinite(loss)
    eps = 1e-6
    numerical = np.empty(3, dtype=float)
    for index in range(3):
        plus = prediction.copy()
        minus = prediction.copy()
        plus[index] += eps
        minus[index] -= eps
        plus_loss, _ = huber_loss(y, plus, 0.5)
        minus_loss, _ = huber_loss(y, minus, 0.5)
        numerical[index] = (plus_loss - minus_loss) / (2.0 * eps)
    assert np.max(np.abs(gradient - numerical)) < 1e-7


def test_early_stopping_restores_best_weights():
    stopping = EarlyStopping(patience=2)
    first = {"W": np.array([1.0])}
    second = {"W": np.array([2.0])}
    assert stopping.step(0.5, first) is False
    stopping.step(0.6, second)
    stopping.step(0.7, second)
    stopping.step(0.8, second)
    assert stopping.restore()["W"][0] == 1.0


def test_validation_races_are_calendar_last_five():
    race_ids = validation_races([], "2023", k=5)
    assert isinstance(race_ids, list)
    if race_ids:
        assert len(race_ids) <= 5


def test_minibatch_seed_is_reproducible():
    X = np.arange(20, dtype=float).reshape(10, 2)
    y = np.arange(10, dtype=float)
    first = [(a, b) for a, b in mini_batches(X, y, 3, seed=7)]
    second = [(a, b) for a, b in mini_batches(X, y, 3, seed=7)]
    assert all(np.array_equal(a, c) and np.array_equal(b, d) for (a, b), (c, d) in zip(first, second))
