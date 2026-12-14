"""Lap-level ridge control model."""

from __future__ import annotations

import numpy as np
from src.models.ridge import ridge_coefficients


class LapRidge:
    def __init__(self, alpha: float = 1.0):
        self.alpha = float(alpha)
        self.fitted_ = False

    def fit(self, X_seq: np.ndarray, X_ctx: np.ndarray, y: np.ndarray):
        X_seq = np.asarray(X_seq, dtype=float)
        X_ctx = np.asarray(X_ctx, dtype=float)
        y = np.asarray(y, dtype=float)
        design = np.column_stack([
            np.ones(len(y)),
            X_seq.reshape(len(y), -1),
            X_ctx,
        ])
        self.coef_ = ridge_coefficients(design, y, self.alpha)
        self.fitted_ = True
        return self

    def predict(self, X_seq: np.ndarray, X_ctx: np.ndarray):
        if not self.fitted_:
            raise RuntimeError("LapRidge must be fit before predict")
        design = np.column_stack([
            np.ones(len(X_seq)),
            np.asarray(X_seq).reshape(len(X_seq), -1),
            np.asarray(X_ctx),
        ])
        return design @ self.coef_
