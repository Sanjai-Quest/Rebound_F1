"""One-hidden-layer MLP for REBOUND post-pit-stop prediction."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.models.ridge import RidgePreprocessor
from src.models.train_utils import Adam, huber_loss


@dataclass
class MLPTrainingHistory:
    train_loss: list[float]
    validation_mae: list[float]
    best_epoch: int


class MLP:
    def __init__(
        self,
        hidden_units: int = 16,
        weight_decay: float = 1e-3,
        learning_rate: float = 1e-3,
        batch_size: int = 32,
        max_epochs: int = 300,
        patience: int = 20,
        delta: float = 0.5,
        seed: int = 0,
    ) -> None:
        if hidden_units <= 0:
            raise ValueError("hidden_units must be positive")
        self.hidden_units = int(hidden_units)
        self.weight_decay = float(weight_decay)
        self.learning_rate = float(learning_rate)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.delta = float(delta)
        self.seed = int(seed)
        self.preprocessor = RidgePreprocessor()
        self.parameters: dict[str, np.ndarray] = {}
        self.history = MLPTrainingHistory([], [], 0)
        self.fitted_ = False

    def _initialise(self, input_units: int, target_median: float) -> None:
        rng = np.random.default_rng(self.seed)
        self.parameters = {
            "W1": rng.normal(
                0.0,
                np.sqrt(2.0 / input_units),
                size=(input_units, self.hidden_units),
            ).astype(float),
            "b1": np.zeros(self.hidden_units, dtype=float),
            "W2": rng.normal(
                0.0,
                0.01,
                size=(self.hidden_units, 1),
            ).astype(float),
            "b2": np.array([target_median], dtype=float),
        }

    def forward(self, X: np.ndarray) -> np.ndarray:
        hidden = np.maximum(
            X @ self.parameters["W1"] + self.parameters["b1"],
            0.0,
        )
        return (hidden @ self.parameters["W2"] + self.parameters["b2"]).reshape(-1)

    def loss_and_grad(
        self,
        X: np.ndarray,
        y: np.ndarray,
    ) -> tuple[float, dict[str, np.ndarray]]:
        prediction = self.forward(X)
        loss, output_gradient = huber_loss(y, prediction, self.delta)
        hidden = np.maximum(
            X @ self.parameters["W1"] + self.parameters["b1"],
            0.0,
        )
        output_gradient = output_gradient[:, None]
        grad_w2 = hidden.T @ output_gradient
        grad_b2 = np.asarray([np.sum(output_gradient)], dtype=float)
        hidden_gradient = output_gradient @ self.parameters["W2"].T
        hidden_gradient *= (hidden > 0.0)
        grad_w1 = X.T @ hidden_gradient
        grad_b1 = np.sum(hidden_gradient, axis=0)
        grad_w1 += self.weight_decay * self.parameters["W1"]
        grad_w2 += self.weight_decay * self.parameters["W2"]
        loss += 0.5 * self.weight_decay * (
            np.sum(self.parameters["W1"] ** 2)
            + np.sum(self.parameters["W2"] ** 2)
        )
        return float(loss), {
            "W1": grad_w1,
            "b1": grad_b1,
            "W2": grad_w2,
            "b2": grad_b2,
        }

    def fit(
        self,
        X_train,
        y_train,
        X_validation=None,
        y_validation=None,
        preprocessor: RidgePreprocessor | None = None,
    ) -> "MLP":
        X_train_frame = X_train if isinstance(X_train, pd.DataFrame) else pd.DataFrame(X_train)
        y_train_values = pd.to_numeric(pd.Series(y_train), errors="coerce").to_numpy(dtype=float)
        valid = np.isfinite(y_train_values)
        X_train_frame = X_train_frame.loc[valid].reset_index(drop=True)
        y_train_values = y_train_values[valid]
        if preprocessor is None:
            train_matrix = self.preprocessor.fit_transform(X_train_frame)
        else:
            if not preprocessor.fitted_:
                raise ValueError("A supplied RidgePreprocessor must already be fitted.")
            self.preprocessor = preprocessor
            train_matrix = self.preprocessor.transform(X_train_frame)
        self._initialise(train_matrix.shape[1], float(np.median(y_train_values)))
        adam = Adam(
            self.parameters,
            learning_rate=self.learning_rate,
            weight_decay=0.0,
        )
        if X_validation is not None and y_validation is not None:
            X_validation_frame = X_validation if isinstance(X_validation, pd.DataFrame) else pd.DataFrame(X_validation)
            validation_matrix = self.preprocessor.transform(X_validation_frame)
            y_validation_values = pd.to_numeric(
                pd.Series(y_validation),
                errors="coerce",
            ).to_numpy(dtype=float)
        else:
            validation_matrix = train_matrix
            y_validation_values = y_train_values

        best_weights = {
            name: value.copy() for name, value in self.parameters.items()
        }
        best_validation_mae = float("inf")
        bad_epochs = 0
        train_losses = []
        validation_maes = []
        rng = np.random.default_rng(self.seed)

        for epoch in range(self.max_epochs):
            indices = rng.permutation(len(y_train_values))
            for start in range(0, len(indices), self.batch_size):
                batch = indices[start:start + self.batch_size]
                _, gradients = self.loss_and_grad(
                    train_matrix[batch],
                    y_train_values[batch],
                )
                adam.step(gradients)
            train_loss, _ = self.loss_and_grad(train_matrix, y_train_values)
            validation_prediction = self.forward(validation_matrix)
            validation_mae = float(
                np.mean(np.abs(y_validation_values - validation_prediction))
            )
            train_losses.append(train_loss)
            validation_maes.append(validation_mae)
            if validation_mae < best_validation_mae:
                best_validation_mae = validation_mae
                best_weights = {
                    name: value.copy() for name, value in self.parameters.items()
                }
                best_epoch = epoch + 1
                bad_epochs = 0
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break

        self.parameters = best_weights
        self.history = MLPTrainingHistory(
            train_loss=train_losses,
            validation_mae=validation_maes,
            best_epoch=best_epoch,
        )
        self.fitted_ = True
        return self

    def predict(self, X) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("MLP must be fit before predict")
        frame = X if isinstance(X, pd.DataFrame) else pd.DataFrame(X)
        matrix = self.preprocessor.transform(frame)
        return self.forward(matrix).astype(float)
