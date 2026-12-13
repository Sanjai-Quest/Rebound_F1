import copy

import numpy as np

from src.models.mlp import MLP


def check_gradients(model, X, y, eps=1e-6):
    x_values = np.asarray(X, dtype=float)
    y_values = np.asarray(y, dtype=float).reshape(-1)
    _, analytic = model.loss_and_grad(x_values, y_values)
    largest = {}
    for name, parameter in model.parameters.items():
        relative_errors = np.empty(parameter.shape, dtype=float)
        for index in np.ndindex(parameter.shape):
            original = float(parameter[index])
            parameter[index] = original + eps
            plus, _ = model.loss_and_grad(x_values, y_values)
            parameter[index] = original - eps
            minus, _ = model.loss_and_grad(x_values, y_values)
            parameter[index] = original
            numerical = (plus - minus) / (2.0 * eps)
            analytical = float(analytic[name][index])
            relative_errors[index] = abs(analytical - numerical) / max(
                1e-12,
                abs(analytical) + abs(numerical),
            )
        largest[name] = float(relative_errors.max())
    return largest


def test_mlp_gradients_pass_finite_difference_check():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(4, 5))
    y = rng.normal(size=4)
    model = MLP(hidden_units=3, weight_decay=0.01, seed=3)
    model.preprocessor.fit_transform(
        __import__("pandas").DataFrame(X)
    )
    model._initialise(5, float(np.median(y)))
    largest = check_gradients(model, X, y)
    assert all(error < 1e-6 for error in largest.values())
    assert largest


def test_gradient_check_catches_broken_gradient():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(4, 5))
    y = rng.normal(size=4)
    model = MLP(hidden_units=3, weight_decay=0.01, seed=4)
    model._initialise(5, float(np.median(y)))
    broken = copy.deepcopy(model)
    original_loss_and_grad = broken.loss_and_grad

    def broken_loss_and_grad(inputs, targets):
        loss, gradients = original_loss_and_grad(inputs, targets)
        gradients["W1"] = gradients["W1"] * 2.0
        return loss, gradients

    broken.loss_and_grad = broken_loss_and_grad
    largest = check_gradients(broken, X, y)
    assert any(error >= 1e-6 for error in largest.values())
