"""Score the frozen nine-model set with saved preprocessing only."""

from __future__ import annotations

from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch
import json
from typing import Iterator

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

from src.data.loaders import load_event_features, load_rollout
from src.models.lap_ridge import LapRidge
from src.models.lstm import LSTM
from src.models.mlp import MLP
from src.models.persistence import AveragingEnsemble, load_model
from src.models.ridge import HuberRidgeRegressor, RidgePreprocessor, RidgeRegressor
from src.models.rnn import VanillaRNN
from src.models.rollout import CONTEXT_NAMES, STEP_NAMES, rollout
from src.models.seq_preprocess import SequencePreprocessor


MODEL_DIRECTORIES = {
    "Huber ridge": "HuberRidge",
    "B1": "B1",
    "MLP": "MLP",
    "E1 event ridge": "E1_event_ridge",
    "E2 event LSTM": "E2_event_lstm",
    "RNN V4 rollout": "RNN_V4_rollout",
    "LSTM V4 rollout": "LSTM_V4_rollout",
    "BL-E2": "BLE2",
    "BL-RNN": "BLRNN",
}

PREDICTION_COLUMNS = {
    "Huber ridge": "huber_ridge",
    "B1": "B1_median",
    "MLP": "mlp",
    "E1 event ridge": "event_sequence_ridge",
    "E2 event LSTM": "event_sequence_lstm",
    "RNN V4 rollout": "rnn_variant",
    "LSTM V4 rollout": "lstm_v4",
    "BL-E2": "BL-E2",
    "BL-RNN": "BL-RNN",
}

COMPONENT_MODELS = {
    "HuberRidge": "Huber ridge",
    "E2_event_lstm": "E2 event LSTM",
    "RNN_V4_rollout": "RNN V4 rollout",
}

FIT_CLASSES = (
    RidgePreprocessor,
    SequencePreprocessor,
    RidgeRegressor,
    HuberRidgeRegressor,
    LapRidge,
    MLP,
    VanillaRNN,
    LSTM,
)


def _forbid_fit(*args, **kwargs):
    raise RuntimeError("Fitting is forbidden during Phase 16 scoring.")


@contextmanager
def no_fit_guard() -> Iterator[None]:
    with ExitStack() as stack:
        for model_class in FIT_CLASSES:
            stack.enter_context(patch.object(model_class, "fit", _forbid_fit))
        yield


def _align_predictions(
    event_ids: pd.Series,
    rollout_index: pd.DataFrame,
    values: np.ndarray,
    model_name: str,
) -> np.ndarray:
    source_ids = rollout_index["event_id"].astype(str)
    if source_ids.duplicated().any() or len(source_ids) != len(values):
        raise ValueError(f"{model_name} predictions do not have unique aligned event IDs.")
    indexed = pd.Series(np.asarray(values, dtype=float), index=source_ids)
    expected_ids = event_ids.astype(str)
    if set(indexed.index) != set(expected_ids):
        missing = sorted(set(expected_ids) - set(indexed.index))
        extra = sorted(set(indexed.index) - set(expected_ids))
        raise ValueError(
            f"{model_name} event IDs differ from event inputs; "
            f"missing={missing[:5]}, extra={extra[:5]}."
        )
    return indexed.reindex(expected_ids).to_numpy(dtype=float)


def _blend_components(model_root: Path, blend_name: str) -> tuple[dict, list[tuple[str, Path]]]:
    config_path = model_root / MODEL_DIRECTORIES[blend_name] / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    if "component_models" in config:
        names = list(config["component_models"])
        weight_paths = list(config.get("component_weights_paths", []))
        model_paths = list(config.get("component_model_paths", []))
        if len(names) != 2 or len(weight_paths) != 2 or len(model_paths) != 2:
            raise ValueError(f"{blend_name} is missing explicit component paths.")
        expected_dirs = [f"models/exp2/{name}" for name in names]
        expected_weights = [f"{directory}/weights.npz" for directory in expected_dirs]
        if model_paths != expected_dirs or weight_paths != expected_weights:
            raise ValueError(f"{blend_name} component paths do not match component names.")
        paths = [(name, ROOT / Path(weight_path).parent) for name, weight_path in zip(names, weight_paths)]
    else:
        hyperparameters = config.get("hyperparameters", {})
        names = [
            hyperparameters.get("ridge_component"),
            hyperparameters.get("sequence_component"),
        ]
        if any(name is None for name in names):
            raise ValueError(f"{blend_name} is missing component names.")
        paths = [(name, model_root / name) for name in names]
    if any(name not in COMPONENT_MODELS for name, _ in paths):
        raise ValueError(f"{blend_name} references an unsupported component.")
    for _, path in paths:
        if not (path / "weights.npz").is_file():
            raise FileNotFoundError(f"Missing blend component weights: {path / 'weights.npz'}")
    return config, paths


def _predict_named_model(
    name: str,
    model,
    X_event: pd.DataFrame,
    X_hist: np.ndarray,
    X_context: np.ndarray,
    X_ctx_step1: np.ndarray,
    X_ctx_step2: np.ndarray,
) -> np.ndarray:
    if name in {"Huber ridge", "B1", "MLP"}:
        return np.asarray(model.predict(X_event), dtype=float)
    if name in {"E1 event ridge", "E2 event LSTM"}:
        return np.asarray(model.predict(X_hist, X_context), dtype=float)
    if name in {"RNN V4 rollout", "LSTM V4 rollout"}:
        members = model.members if isinstance(model, AveragingEnsemble) else [model]
        return np.mean(
            np.vstack([
                rollout(
                    member,
                    None,
                    X_hist,
                    X_ctx_step1,
                    X_ctx_step2,
                    {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
                    reference="mean3",
                )
                for member in members
            ]),
            axis=0,
        )
    raise ValueError(f"Unsupported Phase 16 model: {name}")


def score_season(season: str | int, model_directory: str | Path) -> pd.DataFrame:
    """Load frozen weights, score common events, and return aligned model columns."""
    season_value = str(season)
    if season_value not in {"2023", "2024", "2025"}:
        raise ValueError(f"Unsupported Phase 16 scoring season: {season_value}")

    with no_fit_guard():
        model_root = Path(model_directory).resolve()
        X_event, target, metadata = load_event_features(season_value, common_only=True)
        event_ids = metadata["event_id"].astype(str)
        X_hist, X_ctx1, X_ctx2, _, _, _, rollout_index = load_rollout(
            season_value,
            common_only=True,
        )
        if rollout_index["event_id"].astype(str).duplicated().any():
            raise ValueError("Rollout event IDs must be unique.")
        X_context = np.concatenate([X_ctx1, X_ctx2], axis=1)

        models = {
            name: load_model(model_root / directory)
            for name, directory in MODEL_DIRECTORIES.items()
        }
        raw_predictions = {
            name: _predict_named_model(
                name,
                model,
                X_event,
                X_hist,
                X_context,
                X_ctx1,
                X_ctx2,
            )
            for name, model in models.items()
            if name not in {"BL-E2", "BL-RNN"}
        }
        predictions = {
            name: (
                values
                if name in {"Huber ridge", "B1", "MLP"}
                else _align_predictions(event_ids, rollout_index, values, name)
            )
            for name, values in raw_predictions.items()
        }

        for blend_name in ("BL-E2", "BL-RNN"):
            config, components = _blend_components(model_root, blend_name)
            component_predictions = []
            for component_name, component_path in components:
                semantic_name = COMPONENT_MODELS[component_name]
                component_model = load_model(component_path)
                raw_values = _predict_named_model(
                    semantic_name,
                    component_model,
                    X_event,
                    X_hist,
                    X_context,
                    X_ctx1,
                    X_ctx2,
                )
                if semantic_name in {"Huber ridge", "B1", "MLP"}:
                    component_predictions.append(raw_values)
                else:
                    component_predictions.append(
                        _align_predictions(event_ids, rollout_index, raw_values, semantic_name)
                    )
            predictions[blend_name] = np.asarray(
                models[blend_name].predict(*component_predictions),
                dtype=float,
            )

        frame = metadata.loc[:, ["event_id", "race_id", "driver_id"]].copy()
        frame.insert(3, "target_pace_delta", target.to_numpy(dtype=float))
        for name, column in PREDICTION_COLUMNS.items():
            values = predictions[name]
            if len(values) != len(frame):
                raise ValueError(f"{name} produced {len(values)} predictions for {len(frame)} events.")
            frame[column] = values
        return frame
