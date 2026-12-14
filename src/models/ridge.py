"""Fold-local preprocessing and closed-form ridge regression."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


def ridge_coefficients(
    design: np.ndarray,
    y: np.ndarray,
    alpha: float,
) -> np.ndarray:
    """Solve the intercept-unpenalized ridge normal equations."""
    system = design.T @ design
    penalty = np.eye(system.shape[0], dtype=float) * float(alpha)
    penalty[0, 0] = 0.0
    return np.linalg.solve(system + penalty, design.T @ y)


def huber_ridge_coefficients(
    design: np.ndarray,
    y: np.ndarray,
    alpha: float,
    delta: float = 0.5,
    max_iter: int = 50,
    weight_tolerance: float = 1e-6,
) -> tuple[np.ndarray, int]:
    """Fit Huber ridge by IRLS, starting from the plain ridge solution."""
    coefficients = ridge_coefficients(design, y, alpha)
    weights = np.ones(y.size, dtype=float)
    for iteration in range(max_iter):
        residuals = y - design @ coefficients
        absolute = np.abs(residuals)
        updated_weights = np.ones_like(absolute)
        outliers = absolute > delta
        updated_weights[outliers] = delta / absolute[outliers]
        weighted_design = design * updated_weights[:, None]
        system = design.T @ weighted_design
        penalty = np.eye(system.shape[0], dtype=float) * float(alpha)
        penalty[0, 0] = 0.0
        rhs = design.T @ (updated_weights * y)
        updated = np.linalg.solve(system + penalty, rhs)
        largest_change = float(np.max(np.abs(updated_weights - weights)))
        coefficients = updated
        weights = updated_weights
        if largest_change < weight_tolerance:
            return coefficients, iteration + 1
    return coefficients, max_iter


@dataclass
class RidgePreprocessor:
    """Fit numeric imputation, indicators and standardisation on training rows."""

    medians_: pd.Series = field(default_factory=pd.Series)
    means_: pd.Series = field(default_factory=pd.Series)
    stds_: pd.Series = field(default_factory=pd.Series)
    input_features_: list[str] = field(default_factory=list)
    kept_features_: list[str] = field(default_factory=list)
    dropped_features_: list[str] = field(default_factory=list)
    indicator_features_: list[str] = field(default_factory=list)
    output_features_: list[str] = field(default_factory=list)
    fitted_: bool = False

    @staticmethod
    def _numeric(frame: pd.DataFrame) -> pd.DataFrame:
        numeric = frame.apply(pd.to_numeric, errors="coerce").astype(float)
        return numeric.replace([np.inf, -np.inf], np.nan)

    def fit(self, X: pd.DataFrame) -> "RidgePreprocessor":
        if X.empty:
            raise ValueError("Cannot fit ridge preprocessing on no rows")
        numeric = self._numeric(X)
        self.input_features_ = list(numeric.columns)
        self.medians_ = numeric.median(axis=0, skipna=True)
        all_missing = numeric.columns[numeric.isna().all()].tolist()
        constant = [
            column
            for column in numeric.columns
            if column not in all_missing and numeric[column].nunique(dropna=True) <= 1
        ]
        dropped = set(all_missing + constant)
        self.dropped_features_ = [
            column for column in numeric.columns if column in dropped
        ]
        self.kept_features_ = [
            column for column in numeric.columns if column not in self.dropped_features_
        ]
        self.indicator_features_ = [
            column for column in self.kept_features_ if numeric[column].isna().any()
        ]
        self.output_features_ = list(self.kept_features_) + [
            f"{column}__missing" for column in self.indicator_features_
        ]

        matrix = self._unscaled_matrix(numeric)
        self.means_ = matrix.mean(axis=0) if matrix.shape[1] else pd.Series(dtype=float)
        self.stds_ = matrix.std(axis=0, ddof=0) if matrix.shape[1] else pd.Series(dtype=float)
        self.stds_ = self.stds_.replace(0.0, 1.0)
        self.fitted_ = True
        return self

    def _unscaled_matrix(self, numeric: pd.DataFrame) -> pd.DataFrame:
        kept = numeric.reindex(columns=self.kept_features_)
        if self.kept_features_:
            indicators = kept[self.indicator_features_].isna().astype(float)
            imputed = kept.fillna(self.medians_.reindex(self.kept_features_))
            imputed = imputed.astype(float)
            indicators.columns = [f"{column}__missing" for column in self.indicator_features_]
            return pd.concat([imputed, indicators], axis=1).reindex(
                columns=self.output_features_
            )
        return pd.DataFrame(index=numeric.index)

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("RidgePreprocessor must be fit before transform")
        missing_columns = set(self.input_features_) - set(X.columns)
        if missing_columns:
            raise ValueError(f"Input is missing training features: {sorted(missing_columns)}")
        numeric = self._numeric(X.reindex(columns=self.input_features_))
        matrix = self._unscaled_matrix(numeric)
        if not self.output_features_:
            return np.empty((len(X), 0), dtype=float)
        scaled = (matrix - self.means_) / self.stds_
        return scaled.to_numpy(dtype=float)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        return self.fit(X).transform(X)


class RidgeRegressor:
    """Ridge regression solved with a linear system; optionally Huber IRLS."""

    def __init__(
        self,
        alpha: float = 1.0,
        huber_delta: float | None = None,
        max_iter: int = 50,
        weight_tolerance: float = 1e-6,
    ) -> None:
        if alpha < 0:
            raise ValueError("alpha must be non-negative")
        self.alpha = float(alpha)
        self.huber_delta = huber_delta
        self.max_iter = int(max_iter)
        self.weight_tolerance = float(weight_tolerance)
        self.preprocessor = RidgePreprocessor()
        self.coef_: np.ndarray | None = None
        self.feature_names_: list[str] = []
        self.n_iter_: int = 0

    @staticmethod
    def _with_intercept(X: np.ndarray) -> np.ndarray:
        return np.column_stack([np.ones(X.shape[0], dtype=float), X])

    def _solve(self, design: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
        if np.all(weights == 1.0):
            return ridge_coefficients(design, y, self.alpha)
        weighted_design = design * weights[:, None]
        system = design.T @ weighted_design
        penalty = np.eye(system.shape[0], dtype=float) * self.alpha
        penalty[0, 0] = 0.0
        rhs = design.T @ (weights * y)
        return np.linalg.solve(system + penalty, rhs)

    def fit(
        self,
        X: pd.DataFrame,
        y,
        preprocessor: RidgePreprocessor | None = None,
    ) -> "RidgeRegressor":
        target = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
        if len(X) != target.size:
            raise ValueError("X and y must have the same number of rows")
        valid = np.isfinite(target)
        if not valid.any():
            raise ValueError("Training targets contain no finite values")
        training_X = X.loc[valid].reset_index(drop=True)
        target = target[valid]
        if preprocessor is None:
            transformed = self.preprocessor.fit_transform(training_X)
        else:
            if not preprocessor.fitted_:
                raise ValueError("A supplied RidgePreprocessor must already be fitted.")
            self.preprocessor = preprocessor
            transformed = self.preprocessor.transform(training_X)
        design = self._with_intercept(transformed)
        self.feature_names_ = list(self.preprocessor.output_features_)
        if self.huber_delta is not None:
            if self.huber_delta <= 0:
                raise ValueError("huber_delta must be positive")
            self.coef_, self.n_iter_ = huber_ridge_coefficients(
                design,
                target,
                self.alpha,
                delta=self.huber_delta,
                max_iter=self.max_iter,
                weight_tolerance=self.weight_tolerance,
            )
        else:
            self.coef_ = ridge_coefficients(design, target, self.alpha)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.coef_ is None:
            raise RuntimeError("RidgeRegressor must be fit before predict")
        transformed = self.preprocessor.transform(X)
        return self._with_intercept(transformed) @ self.coef_


class HuberRidgeRegressor(RidgeRegressor):
    """Ridge regression fitted with Huber-loss IRLS."""

    def __init__(
        self,
        alpha: float = 1.0,
        delta: float = 0.5,
        max_iter: int = 50,
        weight_tolerance: float = 1e-6,
    ) -> None:
        super().__init__(
            alpha=alpha,
            huber_delta=delta,
            max_iter=max_iter,
            weight_tolerance=weight_tolerance,
        )
