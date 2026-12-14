"""Standard LSTM with hand-written BPTT."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.models.train_utils import Adam, huber_loss, weighted_loss


@dataclass
class LSTMHistory:
    train_loss: list[float]
    validation_mae: list[float]
    best_epoch: int


class LSTM:
    def __init__(
        self,
        hidden_units: int = 16,
        weight_decay: float = 1e-4,
        learning_rate: float = 1e-3,
        batch_size: int = 256,
        max_epochs: int = 100,
        patience: int = 10,
        delta: float = 0.5,
        loss_type: str = "huber",
        seed: int = 0,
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
        self.history = LSTMHistory([], [], 0)
        self.fitted_ = False

    @staticmethod
    def _orthogonal(rng, shape):
        q, r = np.linalg.qr(rng.normal(size=shape))
        return q * np.sign(np.diag(r))[None, :]

    def _initialise(self, input_units: int, context_units: int, target_median: float) -> None:
        rng = np.random.default_rng(self.seed)
        h = self.hidden_units
        xavier = np.sqrt(6.0 / (input_units + h))
        recurrent = np.sqrt(6.0 / (h + h))
        self.parameters = {}
        for gate in ("i", "f", "g", "o"):
            self.parameters[f"Wx_{gate}"] = rng.uniform(
                -xavier,
                xavier,
                size=(input_units, h),
            )
            self.parameters[f"Wh_{gate}"] = self._orthogonal(
                rng,
                (h, h),
            ) * recurrent
            self.parameters[f"b_{gate}"] = np.zeros(h, dtype=float)
        self.parameters["b_f"][:] = 1.0
        self.parameters["Wo"] = rng.normal(
            0.0,
            0.01,
            size=(h + context_units,),
        )
        self.parameters["bo"] = np.array([target_median], dtype=float)

    def forward(self, X_seq: np.ndarray, X_ctx: np.ndarray, cache: bool = False):
        X_seq = np.asarray(X_seq, dtype=float)
        X_ctx = np.asarray(X_ctx, dtype=float)
        batch, steps, _ = X_seq.shape
        h = np.zeros((batch, self.hidden_units), dtype=float)
        c = np.zeros((batch, self.hidden_units), dtype=float)
        states = []
        for step in range(steps):
            x = X_seq[:, step, :]
            i = 1.0 / (1.0 + np.exp(-np.clip(
                x @ self.parameters["Wx_i"]
                + h @ self.parameters["Wh_i"]
                + self.parameters["b_i"],
                -30,
                30,
            )))
            f = 1.0 / (1.0 + np.exp(-np.clip(
                x @ self.parameters["Wx_f"]
                + h @ self.parameters["Wh_f"]
                + self.parameters["b_f"],
                -30,
                30,
            )))
            g = np.tanh(
                x @ self.parameters["Wx_g"]
                + h @ self.parameters["Wh_g"]
                + self.parameters["b_g"]
            )
            o = 1.0 / (1.0 + np.exp(-np.clip(
                x @ self.parameters["Wx_o"]
                + h @ self.parameters["Wh_o"]
                + self.parameters["b_o"],
                -30,
                30,
            )))
            c = f * c + i * g
            h = o * np.tanh(c)
            states.append((x, h.copy(), c.copy(), i, f, g, o))
        head = np.concatenate([h, X_ctx], axis=1)
        prediction = head @ self.parameters["Wo"] + self.parameters["bo"][0]
        if cache:
            return prediction, states
        return prediction

    def loss_and_grad(
        self,
        X_seq: np.ndarray,
        X_ctx: np.ndarray,
        y: np.ndarray,
        weights=None,
    ) -> tuple[float, dict[str, np.ndarray]]:
        y = np.asarray(y, dtype=float).reshape(-1)
        prediction, states = self.forward(X_seq, X_ctx, cache=True)
        if weights is None:
            weights = np.ones(len(y), dtype=float)
        loss, grad_prediction = weighted_loss(
            y,
            prediction,
            weights,
            loss_type=self.loss_type,
            delta=self.delta,
        )
        grad_head = np.outer(grad_prediction, self.parameters["Wo"])
        grad_Wo = np.concatenate([states[-1][1], X_ctx], axis=1).T @ grad_prediction
        grad_bo = np.array([np.sum(grad_prediction)], dtype=float)
        dh = grad_head[:, :self.hidden_units]
        dc_next = np.zeros_like(dh)
        gradients = {
            name: np.zeros_like(value)
            for name, value in self.parameters.items()
            if name not in {"Wo", "bo"}
        }
        previous_h = np.zeros((len(y), self.hidden_units), dtype=float)
        for step in range(len(states) - 1, -1, -1):
            x, h, c, i, f, g, o = states[step]
            if step > 0:
                previous_h = states[step - 1][1]
            else:
                previous_h = np.zeros_like(h)
            dc = dh * o * (1.0 - np.tanh(c) ** 2)
            if step + 1 < len(states):
                dc = dc + dc_next * states[step + 1][4]
            di = dc * g
            previous_c = np.zeros_like(c)
            if step > 0:
                previous_c = states[step - 1][2]
            df = dc * previous_c
            dg = dc * i
            do = dh * np.tanh(c)
            dz_i = di * i * (1.0 - i)
            dz_f = df * f * (1.0 - f)
            dz_g = dg * (1.0 - g * g)
            dz_o = do * o * (1.0 - o)
            for gate, dz in (("i", dz_i), ("f", dz_f), ("g", dz_g), ("o", dz_o)):
                gradients[f"Wx_{gate}"] += x.T @ dz
                gradients[f"Wh_{gate}"] += previous_h.T @ dz
                gradients[f"b_{gate}"] += dz.sum(axis=0)
            dh = (
                dz_i @ self.parameters["Wh_i"].T
                + dz_f @ self.parameters["Wh_f"].T
                + dz_g @ self.parameters["Wh_g"].T
                + dz_o @ self.parameters["Wh_o"].T
            )
            dc_next = dc

        gradients["Wo"] = grad_Wo
        gradients["bo"] = grad_bo
        for name in gradients:
            if name not in {"bo", "b_i", "b_f", "b_g", "b_o"}:
                gradients[name] += self.weight_decay * self.parameters[name]
        norm = np.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
        if norm > 5.0:
            scale = 5.0 / norm
            gradients = {name: g * scale for name, g in gradients.items()}
        loss += 0.5 * self.weight_decay * sum(
            np.sum(self.parameters[name] ** 2)
            for name in self.parameters
            if name not in {"bo", "b_i", "b_f", "b_g", "b_o"}
        )
        return float(loss), gradients

    def fit(
        self,
        X_seq,
        X_ctx,
        y,
        X_seq_validation=None,
        X_ctx_validation=None,
        y_validation=None,
        preprocessor=None,
        weights=None,
    ) -> "LSTM":
        X_seq = np.asarray(X_seq, dtype=float)
        X_ctx = np.asarray(X_ctx, dtype=float)
        y = np.asarray(y, dtype=float).reshape(-1)
        if weights is None:
            weights = np.ones(len(y), dtype=float)
        if preprocessor is not None:
            X_seq, X_ctx, si, ci = preprocessor.transform(X_seq, X_ctx)
            X_seq = np.concatenate([X_seq, si], axis=-1)
            X_ctx = np.concatenate([X_ctx, ci], axis=-1)
        if X_seq_validation is not None:
            X_seq_validation = np.asarray(X_seq_validation, dtype=float)
            X_ctx_validation = np.asarray(X_ctx_validation, dtype=float)
            X_seq_validation, X_ctx_validation, si, ci = preprocessor.transform(
                X_seq_validation,
                X_ctx_validation,
            )
            X_seq_validation = np.concatenate([X_seq_validation, si], axis=-1)
            X_ctx_validation = np.concatenate([X_ctx_validation, ci], axis=-1)
            y_validation = np.asarray(y_validation, dtype=float).reshape(-1)
        self.preprocessor = preprocessor
        self._initialise(X_seq.shape[-1], X_ctx.shape[-1], float(np.median(y)))
        adam = Adam(self.parameters, learning_rate=self.learning_rate)
        best = {name: value.copy() for name, value in self.parameters.items()}
        best_mae = float("inf")
        bad = 0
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
            if X_seq_validation is not None:
                prediction = self.forward(X_seq_validation, X_ctx_validation)
                mae = float(np.mean(np.abs(y_validation - prediction)))
            else:
                prediction = self.forward(X_seq, X_ctx)
                mae = float(np.mean(np.abs(y - prediction)))
            self.history.validation_mae.append(mae)
            loss, _ = self.loss_and_grad(X_seq, X_ctx, y, weights)
            self.history.train_loss.append(loss)
            if mae < best_mae:
                best_mae = mae
                best = {name: value.copy() for name, value in self.parameters.items()}
                bad = 0
                self.history.best_epoch = epoch + 1
            else:
                bad += 1
                if bad >= self.patience:
                    break
        self.parameters = best
        self.fitted_ = True
        return self

    def predict(self, X_seq, X_ctx):
        if not self.fitted_:
            raise RuntimeError("LSTM must be fit before predict")
        X_seq = np.asarray(X_seq, dtype=float)
        X_ctx = np.asarray(X_ctx, dtype=float)
        if self.preprocessor is not None:
            X_seq, X_ctx, si, ci = self.preprocessor.transform(X_seq, X_ctx)
            X_seq = np.concatenate([X_seq, si], axis=-1)
            X_ctx = np.concatenate([X_ctx, ci], axis=-1)
        return self.forward(X_seq, X_ctx).astype(float)
