"""NumPy/Pandas training utilities for REBOUND neural models."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]


class Adam:
    def __init__(
        self,
        parameters,
        learning_rate: float = 1e-3,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
        weight_decay: float = 0.0,
    ) -> None:
        self.learning_rate = float(learning_rate)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.epsilon = float(epsilon)
        self.weight_decay = float(weight_decay)
        self.parameters = parameters
        self._is_dict = isinstance(parameters, dict)
        values = list(parameters.values()) if self._is_dict else list(parameters)
        self.m = {
            key: np.zeros_like(value, dtype=float)
            for key, value in (parameters.items() if self._is_dict else zip(range(len(values)), values))
        }
        self.v = {
            key: np.zeros_like(value, dtype=float)
            for key, value in (parameters.items() if self._is_dict else zip(range(len(values)), values))
        }
        self.step_number = 0

    def _items(self) -> Iterable[tuple[object, np.ndarray]]:
        if self._is_dict:
            return self.parameters.items()
        return enumerate(self.parameters)

    def step(self, gradients) -> None:
        gradient_items = gradients.items() if isinstance(gradients, dict) else enumerate(gradients)
        gradient_map = dict(gradient_items)
        self.step_number += 1
        for key, parameter in self._items():
            gradient = np.asarray(gradient_map[key], dtype=float)
            gradient = gradient.copy()
            name = str(key).lower()
            if self.weight_decay and "bias" not in name:
                gradient = gradient + self.weight_decay * parameter
            self.m[key] = self.beta1 * self.m[key] + (1.0 - self.beta1) * gradient
            self.v[key] = self.beta2 * self.v[key] + (1.0 - self.beta2) * gradient * gradient
            m_hat = self.m[key] / (1.0 - self.beta1 ** self.step_number)
            v_hat = self.v[key] / (1.0 - self.beta2 ** self.step_number)
            parameter -= self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)


def huber_loss(y, prediction, delta: float) -> tuple[float, np.ndarray]:
    y_values = np.asarray(y, dtype=float).reshape(-1)
    p_values = np.asarray(prediction, dtype=float).reshape(-1)
    if y_values.size != p_values.size:
        raise ValueError("y and prediction must have the same length")
    delta = float(delta)
    residual = p_values - y_values
    absolute = np.abs(residual)
    losses = np.where(
        absolute <= delta,
        0.5 * residual * residual,
        delta * (absolute - 0.5 * delta),
    )
    gradient = np.clip(residual, -delta, delta) / y_values.size
    return float(np.mean(losses)), gradient


def weighted_loss(
    y,
    prediction,
    weights,
    loss_type: str = "huber",
    delta: float = 0.5,
) -> tuple[float, np.ndarray]:
    y_values = np.asarray(y, dtype=float).reshape(-1)
    p_values = np.asarray(prediction, dtype=float).reshape(-1)
    weight_values = np.asarray(weights, dtype=float).reshape(-1)
    if not (y_values.size == p_values.size == weight_values.size):
        raise ValueError("y, prediction and weights must align")
    weight_sum = float(np.sum(weight_values))
    if weight_sum <= 0:
        raise ValueError("weights must have positive sum")
    residual = p_values - y_values
    if loss_type == "huber":
        absolute = np.abs(residual)
        losses = np.where(
            absolute <= delta,
            0.5 * residual * residual,
            delta * (absolute - 0.5 * delta),
        )
        gradient_values = np.clip(residual, -delta, delta)
    elif loss_type == "mse":
        losses = 0.5 * residual * residual
        gradient_values = residual
    else:
        raise ValueError("loss_type must be 'huber' or 'mse'")
    loss = float(np.sum(weight_values * losses) / weight_sum)
    gradient = weight_values * gradient_values / weight_sum
    return loss, gradient


def mini_batches(
    X,
    y,
    batch_size: int,
    seed: int,
    shuffle: bool = True,
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    x_values = np.asarray(X, dtype=float)
    y_values = np.asarray(y, dtype=float).reshape(-1)
    if len(x_values) != y_values.size:
        raise ValueError("X and y must have the same number of rows")
    if batch_size <= 0:
        raise ValueError("batch_size must be positive")
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(y_values)) if shuffle else np.arange(len(y_values))
    for start in range(0, len(y_values), batch_size):
        batch = indices[start:start + batch_size]
        yield x_values[batch], y_values[batch]


minibatch_iterator = mini_batches


class EarlyStopping:
    def __init__(self, patience: int = 20, min_delta: float = 0.0) -> None:
        self.patience = int(patience)
        self.min_delta = float(min_delta)
        self.best_mae = float("inf")
        self.best_weights = None
        self.bad_epochs = 0

    def step(self, mae: float, weights) -> bool:
        mae = float(mae)
        if mae < self.best_mae - self.min_delta:
            self.best_mae = mae
            self.best_weights = {
                key: value.copy() for key, value in weights.items()
            } if isinstance(weights, dict) else [
                value.copy() for value in weights
            ]
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs > self.patience

    should_stop = step

    def restore(self):
        if self.best_weights is None:
            raise RuntimeError("EarlyStopping has no best weights")
        return self.best_weights


def validation_races(train_races, season: str, k: int = 5) -> list[str]:
    if k < 0:
        raise ValueError("k must be non-negative")
    season = str(season)
    if season not in {"2023", "2024", "2025"}:
        raise ValueError("validation_races does not accept the holdout season")
    canonical_path = ROOT / "data" / "processed" / f"canonical_laps_{season}.csv"
    canonical = pd.read_csv(
        canonical_path,
        usecols=["race_id", "lap_start_utc"],
        low_memory=False,
    )
    allowed = {str(race) for race in train_races}
    canonical = canonical.loc[canonical["race_id"].astype(str).isin(allowed)].copy()
    canonical["lap_start_utc"] = pd.to_datetime(
        canonical["lap_start_utc"],
        errors="coerce",
        utc=True,
    )
    dates = (
        canonical.groupby("race_id", as_index=False)["lap_start_utc"]
        .min()
        .sort_values(["lap_start_utc", "race_id"], kind="mergesort")
    )
    races = dates["race_id"].astype(str).tolist()
    if k == 0:
        return []
    return races[-k:]


def check_gradients(model, X, y, eps: float = 1e-6) -> dict[str, float]:
    x_values = np.asarray(X, dtype=float)
    y_values = np.asarray(y, dtype=float).reshape(-1)
    _, analytic = model.loss_and_grad(x_values, y_values)
    parameters = model.parameters
    results = {}
    for name, parameter in parameters.items():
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
        results[str(name)] = float(relative_errors.max())
    return results
