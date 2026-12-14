"""Safe NumPy-based model and preprocessor persistence."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.models.lap_ridge import LapRidge
from src.models.lstm import LSTM
from src.models.mlp import MLP
from src.models.ridge import HuberRidgeRegressor, RidgePreprocessor, RidgeRegressor
from src.models.rnn import VanillaRNN
from src.models.seq_preprocess import SequencePreprocessor


class ConstantModel:
    def __init__(self, value: float) -> None:
        self.value = float(value)

    def predict(self, X, *args, **kwargs) -> np.ndarray:
        return np.full(len(X), self.value, dtype=float)


class AveragingEnsemble:
    def __init__(self, members: list[Any]) -> None:
        if not members:
            raise ValueError("An ensemble must contain at least one model.")
        self.members = list(members)

    def predict(self, *args, **kwargs) -> np.ndarray:
        predictions = [member.predict(*args, **kwargs) for member in self.members]
        return np.mean(np.vstack(predictions), axis=0)


class WeightedBlendModel:
    def __init__(self, ridge_weight: float, sequence_weight: float) -> None:
        if not np.isclose(ridge_weight + sequence_weight, 1.0):
            raise ValueError("Blend weights must sum to one.")
        self.ridge_weight = float(ridge_weight)
        self.sequence_weight = float(sequence_weight)

    def predict(self, ridge_prediction, sequence_prediction) -> np.ndarray:
        ridge_values = np.asarray(ridge_prediction, dtype=float)
        sequence_values = np.asarray(sequence_prediction, dtype=float)
        if ridge_values.shape != sequence_values.shape:
            raise ValueError("Blend predictions must have matching shapes.")
        return (
            self.ridge_weight * ridge_values
            + self.sequence_weight * sequence_values
        )


def _model_members(model) -> list[Any]:
    if isinstance(model, AveragingEnsemble):
        return model.members
    if isinstance(model, (list, tuple)):
        if not model:
            raise ValueError("Cannot save an empty model ensemble.")
        return list(model)
    return [model]


def _model_spec(model, index: int, arrays: dict[str, np.ndarray]) -> dict[str, Any]:
    prefix = f"model_{index}"
    if isinstance(model, ConstantModel):
        return {"kind": "constant", "value": model.value}
    if isinstance(model, WeightedBlendModel):
        key = f"{prefix}_weights"
        arrays[key] = np.asarray(
            [model.ridge_weight, model.sequence_weight],
            dtype=float,
        )
        return {"kind": "weighted_blend", "weights": key}

    if isinstance(model, (HuberRidgeRegressor, RidgeRegressor)):
        if model.coef_ is None:
            raise RuntimeError("Cannot save an unfitted ridge model.")
        key = f"{prefix}_coef"
        arrays[key] = np.asarray(model.coef_, dtype=float)
        return {
            "kind": "huber_ridge" if isinstance(model, HuberRidgeRegressor) else "ridge",
            "attributes": {
                "alpha": model.alpha,
                "delta": model.huber_delta,
                "max_iter": model.max_iter,
                "weight_tolerance": model.weight_tolerance,
                "feature_names": list(model.feature_names_),
                "n_iter": int(model.n_iter_),
            },
            "coefficient": key,
        }

    if isinstance(model, LapRidge):
        if not getattr(model, "fitted_", False):
            raise RuntimeError("Cannot save an unfitted LapRidge model.")
        key = f"{prefix}_coef"
        arrays[key] = np.asarray(model.coef_, dtype=float)
        return {
            "kind": "lap_ridge",
            "attributes": {"alpha": model.alpha},
            "coefficient": key,
        }

    if isinstance(model, (MLP, VanillaRNN, LSTM)):
        if not model.fitted_:
            raise RuntimeError(f"Cannot save an unfitted {type(model).__name__} model.")
        kind = {
            MLP: "mlp",
            VanillaRNN: "rnn",
            LSTM: "lstm",
        }[type(model)]
        if isinstance(model, MLP):
            names = (
                "hidden_units", "weight_decay", "learning_rate", "batch_size",
                "max_epochs", "patience", "delta", "seed",
            )
        else:
            names = (
                "hidden_units", "weight_decay", "learning_rate", "batch_size",
                "max_epochs", "patience", "delta", "seed", "loss_type",
            )
        parameter_keys = {}
        for name, value in model.parameters.items():
            key = f"{prefix}_parameter_{name}"
            arrays[key] = np.asarray(value, dtype=float)
            parameter_keys[name] = key
        return {
            "kind": kind,
            "attributes": {name: getattr(model, name) for name in names},
            "parameters": parameter_keys,
        }

    raise TypeError(f"Unsupported model type: {type(model).__name__}")


def _preprocessor_spec(preprocessor, arrays: dict[str, np.ndarray]) -> dict[str, Any] | None:
    if preprocessor is None:
        return None
    if isinstance(preprocessor, RidgePreprocessor):
        if not preprocessor.fitted_:
            raise RuntimeError("Cannot save an unfitted RidgePreprocessor.")
        for label, series, names in (
            ("medians", preprocessor.medians_, preprocessor.input_features_),
            ("means", preprocessor.means_, preprocessor.output_features_),
            ("stds", preprocessor.stds_, preprocessor.output_features_),
        ):
            arrays[f"preprocessor_{label}"] = series.reindex(names).to_numpy(dtype=float)
        return {
            "kind": "ridge",
            "input_features": list(preprocessor.input_features_),
            "kept_features": list(preprocessor.kept_features_),
            "dropped_features": list(preprocessor.dropped_features_),
            "indicator_features": list(preprocessor.indicator_features_),
            "output_features": list(preprocessor.output_features_),
        }
    if isinstance(preprocessor, SequencePreprocessor):
        if not preprocessor.fitted_:
            raise RuntimeError("Cannot save an unfitted SequencePreprocessor.")
        for name in (
            "step_medians", "context_medians", "step_means", "context_means",
            "step_stds", "context_stds",
        ):
            arrays[f"preprocessor_{name}"] = np.asarray(getattr(preprocessor, name), dtype=float)
        return {
            "kind": "sequence",
            "step_names": list(preprocessor.step_names),
            "context_names": list(preprocessor.context_names),
            "step_missing_names": list(preprocessor.step_missing_names),
            "context_missing_names": list(preprocessor.context_missing_names),
            "step_nan_rates": dict(preprocessor.step_nan_rates),
            "context_nan_rates": dict(preprocessor.context_nan_rates),
        }
    raise TypeError(f"Unsupported preprocessor type: {type(preprocessor).__name__}")


def save_model(model, preprocessor, config: dict[str, Any], path) -> None:
    """Write model weights and preprocessing state to NPZ plus JSON metadata."""
    destination = Path(path)
    destination.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    members = _model_members(model)
    document = dict(config)
    document["_persistence"] = {
        "format_version": 1,
        "weights_file": "weights.npz",
        "models": [
            _model_spec(member, index, arrays)
            for index, member in enumerate(members)
        ],
        "preprocessor": _preprocessor_spec(preprocessor, arrays),
    }
    np.savez_compressed(destination / "weights.npz", **arrays)
    (destination / "config.json").write_text(
        json.dumps(document, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def _load_preprocessor(spec, arrays):
    if spec is None:
        return None
    if spec["kind"] == "ridge":
        preprocessor = RidgePreprocessor()
        preprocessor.input_features_ = list(spec["input_features"])
        preprocessor.kept_features_ = list(spec["kept_features"])
        preprocessor.dropped_features_ = list(spec["dropped_features"])
        preprocessor.indicator_features_ = list(spec["indicator_features"])
        preprocessor.output_features_ = list(spec["output_features"])
        preprocessor.medians_ = pd.Series(
            arrays["preprocessor_medians"],
            index=preprocessor.input_features_,
            dtype=float,
        )
        preprocessor.means_ = pd.Series(
            arrays["preprocessor_means"],
            index=preprocessor.output_features_,
            dtype=float,
        )
        preprocessor.stds_ = pd.Series(
            arrays["preprocessor_stds"],
            index=preprocessor.output_features_,
            dtype=float,
        )
        preprocessor.fitted_ = True
        return preprocessor
    if spec["kind"] == "sequence":
        preprocessor = SequencePreprocessor(
            list(spec["step_names"]),
            list(spec["context_names"]),
        )
        for name in (
            "step_medians", "context_medians", "step_means", "context_means",
            "step_stds", "context_stds",
        ):
            setattr(preprocessor, name, arrays[f"preprocessor_{name}"].copy())
        preprocessor.step_missing_names = list(spec["step_missing_names"])
        preprocessor.context_missing_names = list(spec["context_missing_names"])
        preprocessor.step_nan_rates = dict(spec["step_nan_rates"])
        preprocessor.context_nan_rates = dict(spec["context_nan_rates"])
        preprocessor.fitted_ = True
        return preprocessor
    raise ValueError(f"Unknown preprocessor kind: {spec['kind']}")


def _load_member(spec, arrays, preprocessor):
    kind = spec["kind"]
    if kind == "constant":
        return ConstantModel(spec["value"])
    if kind == "weighted_blend":
        weights = arrays[spec["weights"]]
        return WeightedBlendModel(float(weights[0]), float(weights[1]))
    if kind in {"ridge", "huber_ridge"}:
        attributes = spec["attributes"]
        if kind == "huber_ridge":
            model = HuberRidgeRegressor(
                alpha=attributes["alpha"],
                delta=attributes["delta"],
                max_iter=attributes["max_iter"],
                weight_tolerance=attributes["weight_tolerance"],
            )
        else:
            model = RidgeRegressor(
                alpha=attributes["alpha"],
                max_iter=attributes["max_iter"],
                weight_tolerance=attributes["weight_tolerance"],
            )
        model.preprocessor = preprocessor
        model.coef_ = arrays[spec["coefficient"]].copy()
        model.feature_names_ = list(attributes["feature_names"])
        model.n_iter_ = int(attributes["n_iter"])
        return model
    if kind == "lap_ridge":
        model = LapRidge(alpha=spec["attributes"]["alpha"])
        model.coef_ = arrays[spec["coefficient"]].copy()
        model.fitted_ = True
        return model
    if kind == "mlp":
        model = MLP(**spec["attributes"])
    elif kind == "rnn":
        model = VanillaRNN(**spec["attributes"])
    elif kind == "lstm":
        model = LSTM(**spec["attributes"])
    else:
        raise ValueError(f"Unknown model kind: {kind}")
    model.parameters = {
        name: arrays[key].copy()
        for name, key in spec["parameters"].items()
    }
    model.preprocessor = preprocessor
    model.fitted_ = True
    return model


def load_model(path):
    """Load a persisted model, returning an averaging wrapper for ensembles."""
    directory = Path(path)
    document = json.loads((directory / "config.json").read_text(encoding="utf-8"))
    persistence = document.get("_persistence")
    if not persistence or persistence.get("format_version") != 1:
        raise ValueError(f"Unsupported or missing persistence metadata in {directory}.")
    with np.load(directory / persistence["weights_file"], allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    preprocessor = _load_preprocessor(persistence["preprocessor"], arrays)
    members = [
        _load_member(spec, arrays, preprocessor)
        for spec in persistence["models"]
    ]
    return members[0] if len(members) == 1 else AveragingEnsemble(members)
