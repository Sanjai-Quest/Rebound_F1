"""Sequence preprocessing fitted only on lap-level training windows."""

from __future__ import annotations

import numpy as np


class SequencePreprocessor:
    def __init__(self, step_names: list[str], context_names: list[str]) -> None:
        self.step_names = list(step_names)
        self.context_names = list(context_names)
        self.fitted_ = False

    def fit(self, X_seq: np.ndarray, X_ctx: np.ndarray):
        X_seq = np.asarray(X_seq, dtype=float)
        X_ctx = np.asarray(X_ctx, dtype=float)
        if X_seq.shape[1:] != (5, len(self.step_names)):
            raise ValueError("X_seq shape does not match step feature names")
        if X_ctx.shape[1] != len(self.context_names):
            raise ValueError("X_ctx shape does not match context feature names")

        seq_values = X_seq.reshape(-1, len(self.step_names))
        ctx_values = X_ctx.reshape(-1, len(self.context_names))
        self.step_medians = np.nanmedian(seq_values, axis=0)
        self.context_medians = np.nanmedian(ctx_values, axis=0)
        step_present = np.where(~np.isnan(seq_values), seq_values, np.nan)
        ctx_present = np.where(~np.isnan(ctx_values), ctx_values, np.nan)
        self.step_means = np.nanmean(step_present, axis=0)
        self.context_means = np.nanmean(ctx_present, axis=0)
        self.step_stds = np.nanstd(step_present, axis=0, ddof=0)
        self.context_stds = np.nanstd(ctx_present, axis=0, ddof=0)
        self.step_stds = np.where(self.step_stds == 0, 1.0, self.step_stds)
        self.context_stds = np.where(self.context_stds == 0, 1.0, self.context_stds)
        self.step_missing_names = [
            name for name, values in zip(self.step_names, seq_values.T)
            if np.isnan(values).any()
        ]
        self.context_missing_names = [
            name for name, values in zip(self.context_names, ctx_values.T)
            if np.isnan(values).any()
        ]
        self.step_nan_rates = {
            name: float(np.isnan(values).mean())
            for name, values in zip(self.step_names, seq_values.T)
        }
        self.context_nan_rates = {
            name: float(np.isnan(values).mean())
            for name, values in zip(self.context_names, ctx_values.T)
        }
        self.fitted_ = True
        return self

    def transform(self, X_seq: np.ndarray, X_ctx: np.ndarray):
        if not self.fitted_:
            raise RuntimeError("SequencePreprocessor must be fit before transform")
        X_seq = np.asarray(X_seq, dtype=float).copy()
        X_ctx = np.asarray(X_ctx, dtype=float).copy()
        seq_missing = np.isnan(X_seq)
        ctx_missing = np.isnan(X_ctx)
        for feature_index, name in enumerate(self.step_names):
            if name in self.step_missing_names:
                pass
            X_seq[:, :, feature_index] = np.where(
                seq_missing[:, :, feature_index],
                self.step_medians[feature_index],
                X_seq[:, :, feature_index],
            )
        X_ctx = np.where(
            ctx_missing,
            self.context_medians[None, :],
            X_ctx,
        )
        X_seq = (X_seq - self.step_means[None, None, :]) / self.step_stds[None, None, :]
        X_ctx = (X_ctx - self.context_means[None, :]) / self.context_stds[None, :]

        seq_indicator_names = set(self.step_missing_names)
        ctx_indicator_names = set(self.context_missing_names)
        seq_indicators = np.stack([
            seq_missing[:, :, index].astype(float)
            for index, name in enumerate(self.step_names)
            if name in seq_indicator_names
        ], axis=-1) if seq_indicator_names else np.empty((len(X_seq), 5, 0))
        ctx_indicators = np.stack([
            ctx_missing[:, index].astype(float)
            for index, name in enumerate(self.context_names)
            if name in ctx_indicator_names
        ], axis=-1) if ctx_indicator_names else np.empty((len(X_ctx), 0))
        return X_seq, X_ctx, seq_indicators, ctx_indicators
