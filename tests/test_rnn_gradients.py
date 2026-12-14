import copy

import numpy as np

from src.models.rnn import VanillaRNN


def check_rnn_gradients(model, X_seq, X_ctx, y, eps=1e-6):
    _, analytic = model.loss_and_grad(X_seq, X_ctx, y)
    largest = {}
    for name, parameter in model.parameters.items():
        errors = np.empty(parameter.shape, dtype=float)
        for index in np.ndindex(parameter.shape):
            original = float(parameter[index])
            parameter[index] = original + eps
            plus, _ = model.loss_and_grad(X_seq, X_ctx, y)
            parameter[index] = original - eps
            minus, _ = model.loss_and_grad(X_seq, X_ctx, y)
            parameter[index] = original
            numerical = (plus - minus) / (2.0 * eps)
            errors[index] = abs(float(analytic[name][index]) - numerical) / max(
                1e-12,
                abs(float(analytic[name][index])) + abs(numerical),
            )
        largest[name] = float(errors.max())
    return largest


def test_rnn_gradients_pass():
    rng = np.random.default_rng(12)
    X_seq = rng.normal(size=(3, 5, 4))
    X_ctx = rng.normal(size=(3, 2))
    y = rng.normal(size=3)
    model = VanillaRNN(hidden_units=3, weight_decay=0.01, seed=12)
    model._initialise(4, 2, float(np.median(y)))
    largest = check_rnn_gradients(model, X_seq, X_ctx, y)
    assert all(error < 1e-6 for error in largest.values())


def test_rnn_broken_gradient_check_fails():
    rng = np.random.default_rng(13)
    X_seq = rng.normal(size=(3, 5, 4))
    X_ctx = rng.normal(size=(3, 2))
    y = rng.normal(size=3)
    model = VanillaRNN(hidden_units=3, weight_decay=0.01, seed=13)
    model._initialise(4, 2, float(np.median(y)))
    original = model.loss_and_grad

    def broken(X_seq, X_ctx, y):
        loss, gradients = original(X_seq, X_ctx, y)
        gradients["Wx"] = gradients["Wx"] * 2.0
        return loss, gradients

    model.loss_and_grad = broken
    largest = check_rnn_gradients(model, X_seq, X_ctx, y)
    assert any(error >= 1e-6 for error in largest.values())
