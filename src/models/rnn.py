"""Vanilla recurrent network with hand-written backpropagation through time."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.models.train_utils import Adam, huber_loss, weighted_loss


@dataclass
class RNNHistory:
    train_loss: list[float]
    validation_mae: list[float]
    best_epoch: int


class VanillaRNN:
    def __init__(
        self,
        hidden_units: int = 16,
        weight_decay: float = 1e-4,
        learning_rate: float = 1e-3,
        batch_size: int = 256,
        max_epochs: int = 100,
        patience: int = 10,
        delta: float = 0.5,
        seed: int = 0,
        loss_type: str = "huber",
    ) -> None:
        self.hidden_units = int(hidden_units)
        self.weight_decay = float(weight_decay)
        self.learning_rate = float(learning_rate)
        self.batch_size = int(batch_size)
        self.max_epochs = int(max_epochs)
        self.patience = int(patience)
        self.delta = float(delta)
        self.loss_type = loss_type
        self.seed = int(seed)
        self.preprocessor = None
        self.parameters: dict[str, np.ndarray] = {}
        self.history = RNNHistory([], [], 0)
        self.fitted_ = False

    @staticmethod
    def _orthogonal(rng: np.random.Generator, rows: int, cols: int) -> np.ndarray:
        a = rng.normal(size=(rows, cols))
        q, r = np.linalg.qr(a)
        diagonal = np.diag(r)
        q *= np.sign(diagonal)[None, :]
        return q

    def _initialise(self, input_units: int, context_units: int, target_median: float) -> None:
        rng = np.random.default_rng(self.seed)
        limit = np.sqrt(6.0 / (input_units + self.hidden_units))
        self.parameters = {
            "Wx": rng.uniform(
                -limit,
                limit,
                size=(input_units, self.hidden_units),
            ).astype(float),
            "Wh": self._orthogonal(
                rng,
                self.hidden_units,
                self.hidden_units,
            ).astype(float),
            "bh": np.zeros(self.hidden_units, dtype=float),
            "Wo": rng.normal(
                0.0,
                0.01,
                size=(self.hidden_units + context_units,),
            ).astype(float),
            "bo": np.array([target_median], dtype=float),
        }

    def forward(
        self,
        X_seq: np.ndarray,
        X_ctx: np.ndarray,
        cache: bool = False,
    ):
        X_seq = np.asarray(X_seq, dtype=float)
        X_ctx = np.asarray(X_ctx, dtype=float)
        batch_size = len(X_seq)
        hidden = np.zeros((batch_size, self.hidden_units), dtype=float)
        states = [hidden.copy()]
        preactivations = []
        for step in range(X_seq.shape[1]):
            z = X_seq[:, step, :] @ self.parameters["Wx"] + hidden @ self.parameters["Wh"] + self.parameters["bh"]
            preactivations.append(z)
            hidden = np.tanh(z)
            states.append(hidden.copy())
        head_input = np.concatenate([hidden, X_ctx], axis=1)
        prediction = head_input @ self.parameters["Wo"] + self.parameters["bo"][0]
        if cache:
            return prediction, (states, preactivations, head_input)
        return prediction

    def loss_and_grad(
        self,
        X_seq: np.ndarray,
        X_ctx: np.ndarray,
        y: np.ndarray,
        weights=None,
    ) -> tuple[float, dict[str, np.ndarray]]:
        y = np.asarray(y, dtype=float).reshape(-1)
        if weights is None:
            weights = np.ones(len(y), dtype=float)
        prediction, (states, preactivations, head_input) = self.forward(
            X_seq,
            X_ctx,
            cache=True,
        )
        loss, grad_prediction = weighted_loss(
            y,
            prediction,
            weights,
            loss_type=self.loss_type,
            delta=self.delta,
        )
        grad_prediction = grad_prediction.reshape(-1)
        grad_Wo = head_input.T @ grad_prediction[:, None]
        grad_Wo = grad_Wo.reshape(-1)
        grad_bo = np.array([np.sum(grad_prediction)], dtype=float)
        grad_head = np.outer(grad_prediction, self.parameters["Wo"])
        grad_hidden = grad_head[:, :self.hidden_units]

        grad_Wx = np.zeros_like(self.parameters["Wx"])
        grad_Wh = np.zeros_like(self.parameters["Wh"])
        grad_bh = np.zeros_like(self.parameters["bh"])
        for step in range(X_seq.shape[1] - 1, -1, -1):
            tanh_derivative = 1.0 - states[step + 1] ** 2
            dz = grad_hidden * tanh_derivative
            grad_Wx += X_seq[:, step, :].T @ dz
            grad_Wh += states[step].T @ dz
            grad_bh += dz.sum(axis=0)
            grad_hidden = dz @ self.parameters["Wh"].T

        grad_Wx += self.weight_decay * self.parameters["Wx"]
        grad_Wh += self.weight_decay * self.parameters["Wh"]
        grad_Wo += self.weight_decay * self.parameters["Wo"]
        loss += 0.5 * self.weight_decay * (
            np.sum(self.parameters["Wx"] ** 2)
            + np.sum(self.parameters["Wh"] ** 2)
            + np.sum(self.parameters["Wo"] ** 2)
        )
        gradients = {
            "Wx": grad_Wx,
            "Wh": grad_Wh,
            "bh": grad_bh,
            "Wo": grad_Wo,
            "bo": grad_bo,
        }
        norm = np.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
        if norm > 5.0:
            scale = 5.0 / norm
            gradients = {name: gradient * scale for name, gradient in gradients.items()}
        return float(loss), gradients

    def fit(
        self,
        X_seq: np.ndarray,
        X_ctx: np.ndarray,
        y: np.ndarray,
        X_seq_validation=None,
        X_ctx_validation=None,
        y_validation=None,
        preprocessor=None,
        weights=None,
    ) -> "VanillaRNN":
        X_seq = np.asarray(X_seq, dtype=float)
        X_ctx = np.asarray(X_ctx, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if weights is None:
            weights = np.ones(len(y), dtype=float)
        if preprocessor is not None:
            X_seq, X_ctx, seq_indicators, ctx_indicators = preprocessor.transform(X_seq, X_ctx)
            X_seq = np.concatenate([X_seq, seq_indicators], axis=-1)
            X_ctx = np.concatenate([X_ctx, ctx_indicators], axis=-1)
        if X_seq_validation is not None:
            X_seq_validation = np.asarray(X_seq_validation, dtype=float)
            X_ctx_validation = np.asarray(X_ctx_validation, dtype=float)
            X_seq_validation, X_ctx_validation, seq_indicators, ctx_indicators = preprocessor.transform(
                X_seq_validation,
                X_ctx_validation,
            )
            X_seq_validation = np.concatenate([X_seq_validation, seq_indicators], axis=-1)
            X_ctx_validation = np.concatenate([X_ctx_validation, ctx_indicators], axis=-1)
            y_validation = np.asarray(y_validation, dtype=float).reshape(-1)
        self.preprocessor = preprocessor
        self._initialise(X_seq.shape[-1], X_ctx.shape[-1], float(np.median(y)))
        adam = Adam(self.parameters, learning_rate=self.learning_rate, weight_decay=0.0)
        best_weights = {name: value.copy() for name, value in self.parameters.items()}
        best_mae = float("inf")
        bad_epochs = 0
        rng = np.random.default_rng(self.seed)

        for epoch in range(self.max_epochs):
            indices = rng.permutation(len(y))
            for start in range(0, len(y), self.batch_size):
                batch = indices[start:start + self.batch_size]
                _, gradients = self.loss_and_grad(
                    X_seq[batch],
                    X_ctx[batch],
                    y[batch],
                    weights[batch],
                )
                adam.step(gradients)
            train_loss, _ = self.loss_and_grad(X_seq, X_ctx, y)
            self.history.train_loss.append(train_loss)
            if X_seq_validation is not None:
                prediction = self.forward(X_seq_validation, X_ctx_validation)
                validation_mae = float(np.mean(np.abs(y_validation - prediction)))
            else:
                prediction = self.forward(X_seq, X_ctx)
                validation_mae = float(np.mean(np.abs(y - prediction)))
            self.history.validation_mae.append(validation_mae)
            if validation_mae < best_mae:
                best_mae = validation_mae
                best_weights = {name: value.copy() for name, value in self.parameters.items()}
                bad_epochs = 0
                self.history.best_epoch = epoch + 1
            else:
                bad_epochs += 1
                if bad_epochs >= self.patience:
                    break
        self.parameters = best_weights
        self.fitted_ = True
        return self

    def predict(self, X_seq: np.ndarray, X_ctx: np.ndarray) -> np.ndarray:
        if not self.fitted_:
            raise RuntimeError("VanillaRNN must be fit before predict")
        X_seq = np.asarray(X_seq, dtype=float)
        X_ctx = np.asarray(X_ctx, dtype=float)
        if self.preprocessor is not None:
            X_seq, X_ctx, seq_indicators, ctx_indicators = self.preprocessor.transform(
                X_seq,
                X_ctx,
            )
            X_seq = np.concatenate([X_seq, seq_indicators], axis=-1)
            X_ctx = np.concatenate([X_ctx, ctx_indicators], axis=-1)
        return self.forward(X_seq, X_ctx).astype(float)
