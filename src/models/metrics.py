"""Prediction metrics and race-level bootstrap confidence intervals."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _vectors(y, p) -> tuple[np.ndarray, np.ndarray]:
    y_values = np.asarray(y, dtype=float).reshape(-1)
    p_values = np.asarray(p, dtype=float).reshape(-1)
    if y_values.size != p_values.size:
        raise ValueError("y and p must have the same length")
    valid = np.isfinite(y_values) & np.isfinite(p_values)
    return y_values[valid], p_values[valid]


def mae(y, p) -> float:
    y_values, p_values = _vectors(y, p)
    if y_values.size == 0:
        return float("nan")
    return float(np.mean(np.abs(y_values - p_values)))


def rmse(y, p) -> float:
    y_values, p_values = _vectors(y, p)
    if y_values.size == 0:
        return float("nan")
    return float(np.sqrt(np.mean((y_values - p_values) ** 2)))


def median_ae(y, p) -> float:
    y_values, p_values = _vectors(y, p)
    if y_values.size == 0:
        return float("nan")
    return float(np.median(np.abs(y_values - p_values)))


def within(y, p, tol) -> float:
    y_values, p_values = _vectors(y, p)
    if y_values.size == 0:
        return float("nan")
    tol = float(tol)
    if tol < 0:
        raise ValueError("tol must be non-negative")
    return float(np.mean(np.abs(y_values - p_values) <= tol))


def race_bootstrap_ci(
    y,
    p,
    race_ids,
    n: int = 1000,
    seed: int = 0,
) -> tuple[float, float]:
    """Bootstrap MAE by resampling races, retaining every repeat event."""
    y_values, p_values = _vectors(y, p)
    races = np.asarray(race_ids, dtype=str).reshape(-1)
    if races.size != np.asarray(y).reshape(-1).size:
        raise ValueError("race_ids must align with y and p")
    valid = np.isfinite(np.asarray(y, dtype=float).reshape(-1)) & np.isfinite(
        np.asarray(p, dtype=float).reshape(-1)
    )
    races = races[valid]
    if y_values.size == 0:
        return float("nan"), float("nan")
    if n <= 0:
        raise ValueError("n must be positive")

    unique_races = np.unique(races)
    if unique_races.size == 0:
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    estimates = np.empty(int(n), dtype=float)
    for index in range(int(n)):
        chosen = rng.choice(unique_races, size=unique_races.size, replace=True)
        selected_y = []
        selected_p = []
        for race in chosen:
            mask = races == race
            selected_y.append(y_values[mask])
            selected_p.append(p_values[mask])
        resampled_y = np.concatenate(selected_y)
        resampled_p = np.concatenate(selected_p)
        estimates[index] = mae(resampled_y, resampled_p)

    low, high = np.percentile(estimates, [2.5, 97.5])
    return float(low), float(high)
