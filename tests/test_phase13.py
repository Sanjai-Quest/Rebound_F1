import numpy as np

from src.models.rollout import CONTEXT_NAMES, STEP_NAMES, rollout
from src.models.train_utils import weighted_loss


def test_weighted_huber_and_mse_gradients():
    y = np.array([0.0, 1.0])
    prediction = np.array([0.2, 0.8])
    weights = np.array([1.0, 10.0])
    for loss_type in ("huber", "mse"):
        loss, gradient = weighted_loss(y, prediction, weights, loss_type=loss_type, delta=0.5)
        eps = 1e-6
        numerical = np.empty(2)
        for index in range(2):
            plus = prediction.copy()
            minus = prediction.copy()
            plus[index] += eps
            minus[index] -= eps
            plus_loss, _ = weighted_loss(y, plus, weights, loss_type=loss_type, delta=0.5)
            minus_loss, _ = weighted_loss(y, minus, weights, loss_type=loss_type, delta=0.5)
            numerical[index] = (plus_loss - minus_loss) / (2.0 * eps)
        assert np.max(np.abs(gradient - numerical)) < 1e-7


class Oracle:
    def __init__(self, delta1, delta2):
        self.delta1 = delta1
        self.delta2 = delta2
        self.call = 0

    def predict(self, X_seq, X_ctx):
        self.call += 1
        return self.delta1 if self.call == 1 else self.delta2


def test_rollout_mean3_matches_oracle():
    X_hist = np.zeros((2, 5, 15), dtype=float)
    X_hist[:, :, 0] = np.array([[90, 91, 92, 93, 94], [80, 81, 82, 83, 84]], dtype=float)
    X_hist[:, :, 1:4] = 10.0
    X_ctx1 = np.zeros((2, 10), dtype=float)
    X_ctx2 = np.zeros((2, 10), dtype=float)
    delta1 = np.array([-1.0, -2.0])
    delta2 = np.array([-1.5, -1.0])
    model = Oracle(delta1, delta2)
    prediction = rollout(
        model,
        None,
        X_hist,
        X_ctx1,
        X_ctx2,
        {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
        reference="mean3",
    )
    ref1 = np.mean(X_hist[:, -3:, 0], axis=1)
    lap1 = ref1 + delta1
    shifted = np.concatenate(
        [X_hist[:, 1:, :], np.concatenate(
            [lap1[:, None], np.zeros((2, 14))],
            axis=1,
        )[:, None, :]],
        axis=1,
    )
    ref2 = np.mean(shifted[:, -3:, 0], axis=1)
    lap2 = ref2 + delta2
    expected = (lap1 + lap2) / 2.0 - ref1
    assert np.max(np.abs(prediction - expected)) < 1e-12
