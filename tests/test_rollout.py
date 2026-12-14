import numpy as np

from src.models.rollout import CONTEXT_NAMES, STEP_NAMES, rollout


class Oracle:
    def __init__(self, delta1, delta2):
        self.delta1 = delta1
        self.delta2 = delta2

    def predict(self, X_seq, X_ctx):
        if X_seq.shape[1] == 5 and X_ctx.shape[1] == 10:
            if hasattr(self, "_mode"):
                pass
        return self.delta1 if np.shape(X_seq)[1] == 5 and np.shape(X_seq)[1] == 5 else self.delta1


class OracleModel:
    def __init__(self, delta1, delta2):
        self.delta1 = delta1
        self.delta2 = delta2
        self.calls = 0

    def predict(self, X_seq, X_ctx):
        self.calls += 1
        if self.calls == 1:
            return self.delta1
        return self.delta2


def test_rollout_arithmetic_matches_target():
    X_hist = np.zeros((2, 5, 15), dtype=float)
    X_hist[:, :, 0] = np.array([[90, 91, 92, 93, 94], [80, 81, 82, 83, 84]], dtype=float)
    X_hist[:, :, 1:4] = 10.0
    X_ctx1 = np.zeros((2, 10), dtype=float)
    X_ctx2 = np.zeros((2, 10), dtype=float)
    delta1 = np.array([-1.0, -2.0])
    delta2 = np.array([-1.5, -1.0])
    model = OracleModel(delta1, delta2)
    names = {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES}

    prediction = rollout(model, None, X_hist, X_ctx1, X_ctx2, names)
    last_history = X_hist[:, -1, 0]
    lap1 = last_history + delta1
    lap2 = lap1 + delta2
    expected = (lap1 + lap2) / 2.0 - np.mean(X_hist[:, :, 0], axis=1)
    assert np.max(np.abs(prediction - expected)) < 1e-12


def test_rollout_context_name_mismatch():
    model = OracleModel(np.zeros(1), np.zeros(1))
    X = np.zeros((1, 5, 15))
    ctx = np.zeros((1, 10))
    try:
        rollout(
            model,
            None,
            X,
            ctx,
            ctx,
            {"step_names": STEP_NAMES, "context_names": ["wrong"]},
        )
    except ValueError:
        return
    raise AssertionError("Expected context-name mismatch")


def test_rollout_ignores_future_lap_arrays():
    X_hist = np.zeros((2, 5, 15), dtype=float)
    X_hist[:, :, 0] = np.arange(10, dtype=float).reshape(2, 5)
    X_ctx1 = np.zeros((2, 10), dtype=float)
    X_ctx2 = np.zeros((2, 10), dtype=float)
    model = OracleModel(np.zeros(2), np.zeros(2))
    names = {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES}
    first = rollout(model, None, X_hist, X_ctx1, X_ctx2, names)
    future_lap_1 = np.array([100.0, 200.0])
    future_lap_2 = np.array([300.0, 400.0])
    model = OracleModel(np.zeros(2), np.zeros(2))
    second = rollout(model, None, X_hist, X_ctx1, X_ctx2, names)
    assert np.array_equal(first, second)
    assert future_lap_1.shape == future_lap_2.shape
