"""Run Phase 14 model persistence, blend selection and freeze proposal."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_phase13_5 import (
    fit_event_models,
    fit_event_sequence_models,
    train_lstm_v4,
    train_rnn_v4,
)
from src.data.loaders import load_event_features, load_rollout, load_seq_windows
from src.models.lap_ridge import LapRidge
from src.models.lstm import LSTM
from src.models.metrics import (
    mae,
    paired_race_bootstrap_diff,
    race_bootstrap_ci,
    rmse,
    within,
)
from src.models.persistence import (
    AveragingEnsemble,
    ConstantModel,
    WeightedBlendModel,
    load_model,
    save_model,
)
from src.models.ridge import HuberRidgeRegressor
from src.models.rollout import CONTEXT_NAMES, STEP_NAMES, rollout
from src.models.rnn import VanillaRNN
from src.models.seq_preprocess import SequencePreprocessor
from src.models.train_utils import validation_races


RESULTS = ROOT / "results"
MODELS = ROOT / "models" / "setupB"
PROPOSAL_PATH = ROOT / "configs" / "frozen_model_proposal.json"
REPORT = ROOT / "reports" / "phase14_selection.md"
WEIGHTS = (0.0, 0.1, 0.2, 0.3, 0.5)


def _max_abs(left, right) -> float:
    left_values = np.asarray(left, dtype=float)
    right_values = np.asarray(right, dtype=float)
    if left_values.shape != right_values.shape:
        raise ValueError(f"Prediction shapes differ: {left_values.shape} vs {right_values.shape}")
    return float(np.max(np.abs(left_values - right_values))) if left_values.size else 0.0


def _aligned_predictions(event_ids, predictions, expected):
    ids = pd.Series(event_ids).astype(str).to_numpy()
    values = np.asarray(predictions, dtype=float)
    if len(ids) != len(values):
        raise ValueError("Prediction rows do not align with event identifiers.")
    mapping = pd.Series(values, index=ids)
    if mapping.index.has_duplicates:
        raise ValueError("Prediction event identifiers are not unique.")
    return mapping.reindex(expected)


def _train_validation_predictions():
    X_event, y_event, meta_event = load_event_features("2023", common_only=True)
    event_races = meta_event["race_id"].astype(str)
    heldout_races = set(validation_races(set(event_races), "2023", k=5))
    event_train = ~event_races.isin(heldout_races).to_numpy()
    event_validation = ~event_train
    event_ids = meta_event["event_id"].astype(str)
    event_lookup = pd.DataFrame({
        "event_id": event_ids,
        "target": y_event.to_numpy(dtype=float),
        "race_id": event_races.to_numpy(),
    }).set_index("event_id")

    huber = HuberRidgeRegressor(alpha=100.0).fit(
        X_event.loc[event_train],
        y_event.to_numpy(dtype=float)[event_train],
    )
    huber_val = pd.Series(
        huber.predict(X_event.loc[event_validation]),
        index=event_ids.loc[event_validation],
    )

    X_hist, X_ctx1, X_ctx2, _, _, y_rollout, rollout_index = load_rollout(
        "2023",
        common_only=True,
    )
    X_ctx = np.concatenate([X_ctx1, X_ctx2], axis=1)
    rollout_races = rollout_index["race_id"].astype(str)
    rollout_train = ~rollout_races.isin(heldout_races).to_numpy()
    rollout_validation = ~rollout_train
    event_lstm_pre = SequencePreprocessor(
        STEP_NAMES,
        [f"context_{index}" for index in range(X_ctx.shape[1])],
    )
    event_lstm_pre.fit(X_hist[rollout_train], X_ctx[rollout_train])
    event_config = pd.read_csv(RESULTS / "phase13_event_sequence.csv")
    event_config = event_config.loc[event_config["model"].eq("E2_event_lstm")].iloc[0]
    event_models = []
    for seed in range(5):
        model = LSTM(
            hidden_units=int(event_config["hidden_units"]),
            weight_decay=float(event_config["weight_decay"]),
            seed=seed,
            loss_type="huber",
            max_epochs=100,
            patience=10,
        )
        model.fit(
            X_hist[rollout_train],
            X_ctx[rollout_train],
            y_rollout[rollout_train],
            X_hist[rollout_validation],
            X_ctx[rollout_validation],
            y_rollout[rollout_validation],
            preprocessor=event_lstm_pre,
        )
        event_models.append(model)
    event_lstm_val = np.mean(
        np.vstack([
            model.predict(X_hist[rollout_validation], X_ctx[rollout_validation])
            for model in event_models
        ]),
        axis=0,
    )
    event_lstm_val = pd.Series(
        event_lstm_val,
        index=rollout_index.loc[rollout_validation, "event_id"].astype(str),
    )

    X_seq, C_seq, y_seq, _, seq_index = load_seq_windows("2023")
    sequence_races = seq_index["race_id"].astype(str)
    sequence_train = ~sequence_races.isin(heldout_races).to_numpy()
    sequence_validation = ~sequence_train
    sequence_pre = SequencePreprocessor(STEP_NAMES, CONTEXT_NAMES)
    sequence_pre.fit(X_seq[sequence_train], C_seq[sequence_train])
    weights = np.ones(int(sequence_train.sum()), dtype=float)
    jump_positions = (
        seq_index.loc[sequence_train, "jump_position"]
        .fillna(0)
        .to_numpy(dtype=int)
    )
    weights[jump_positions == 5] = 10.0
    train_targets = (
        y_seq[sequence_train]
        + X_seq[sequence_train, -1, 0]
        - np.mean(X_seq[sequence_train, -3:, 0], axis=1)
    )
    validation_targets = (
        y_seq[sequence_validation]
        + X_seq[sequence_validation, -1, 0]
        - np.mean(X_seq[sequence_validation, -3:, 0], axis=1)
    )
    rnn_models = []
    for seed in range(5):
        model = VanillaRNN(
            hidden_units=16,
            weight_decay=0.01,
            loss_type="mse",
            seed=seed,
        )
        model.fit(
            X_seq[sequence_train],
            C_seq[sequence_train],
            train_targets,
            X_seq[sequence_validation],
            C_seq[sequence_validation],
            validation_targets,
            preprocessor=sequence_pre,
            weights=weights,
        )
        rnn_models.append(model)
    validation_rollout = rollout_races.isin(heldout_races).to_numpy()
    rnn_val = np.mean(
        np.vstack([
            rollout(
                model,
                sequence_pre,
                X_hist[validation_rollout],
                X_ctx1[validation_rollout],
                X_ctx2[validation_rollout],
                {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
                reference="mean3",
            )
            for model in rnn_models
        ]),
        axis=0,
    )
    rnn_val = pd.Series(
        rnn_val,
        index=rollout_index.loc[validation_rollout, "event_id"].astype(str),
    )

    candidate_ids = (
        set(huber_val.index)
        & set(event_lstm_val.index)
        & set(rnn_val.index)
        & set(event_lookup.index)
    )
    ordered_ids = sorted(candidate_ids)
    if not ordered_ids:
        raise ValueError("No common held-out 2023 events are available for blend selection.")
    y = event_lookup.loc[ordered_ids, "target"].to_numpy(dtype=float)
    races = event_lookup.loc[ordered_ids, "race_id"].astype(str).to_numpy()
    return {
        "heldout_races": sorted(heldout_races),
        "event_ids": ordered_ids,
        "y": y,
        "race_ids": races,
        "huber": huber_val.reindex(ordered_ids).to_numpy(dtype=float),
        "event_lstm": event_lstm_val.reindex(ordered_ids).to_numpy(dtype=float),
        "rnn": rnn_val.reindex(ordered_ids).to_numpy(dtype=float),
        "huber_mae": mae(y, huber_val.reindex(ordered_ids)),
        "event_models": event_models,
        "event_preprocessor": event_lstm_pre,
        "event_ridge": LapRidge(alpha=100.0).fit(
            X_hist,
            X_ctx,
            y_rollout,
        ),
    }


def _choose_weight(y, ridge, sequence):
    y = np.asarray(y, dtype=float)
    ridge = np.asarray(ridge, dtype=float)
    sequence = np.asarray(sequence, dtype=float)
    rows = []
    for weight in WEIGHTS:
        prediction = (1.0 - weight) * ridge + weight * sequence
        rows.append({
            "weight": weight,
            "validation_mae": mae(y, prediction),
        })
    best_mae = min(row["validation_mae"] for row in rows)
    chosen_weight = min(
        row["weight"]
        for row in rows
        if row["validation_mae"] <= best_mae + 0.005
    )
    return rows, chosen_weight


def _fit_no_mandate_rnn():
    X_seq, C_seq, y_seq, _, index = load_seq_windows("2023")
    keep = ~index["race_id"].astype(str).eq("2023_qatar_grand_prix").to_numpy()
    X_seq, C_seq, y_seq = X_seq[keep], C_seq[keep], y_seq[keep]
    index = index.loc[keep].reset_index(drop=True)
    val_races = set(validation_races(set(index["race_id"].astype(str)), "2023", k=5))
    train_mask = ~index["race_id"].astype(str).isin(val_races).to_numpy()
    val_mask = ~train_mask
    preprocessor = SequencePreprocessor(STEP_NAMES, CONTEXT_NAMES)
    preprocessor.fit(X_seq[train_mask], C_seq[train_mask])
    weights = np.ones(int(train_mask.sum()), dtype=float)
    jumps = index.loc[train_mask, "jump_position"].fillna(0).to_numpy(dtype=int)
    weights[jumps == 5] = 10.0
    train_y = y_seq[train_mask] + X_seq[train_mask, -1, 0] - np.mean(
        X_seq[train_mask, -3:, 0],
        axis=1,
    )
    validation_y = y_seq[val_mask] + X_seq[val_mask, -1, 0] - np.mean(
        X_seq[val_mask, -3:, 0],
        axis=1,
    )
    models = []
    for seed in range(5):
        model = VanillaRNN(
            hidden_units=16,
            weight_decay=0.01,
            loss_type="mse",
            seed=seed,
        )
        model.fit(
            X_seq[train_mask],
            C_seq[train_mask],
            train_y,
            X_seq[val_mask],
            C_seq[val_mask],
            validation_y,
            preprocessor=preprocessor,
            weights=weights,
        )
        models.append(model)
    hist24, ctx124, ctx224, _, _, _, index24 = load_rollout("2024", common_only=True)
    predictions = np.mean(
        np.vstack([
            rollout(
                model,
                preprocessor,
                hist24,
                ctx124,
                ctx224,
                {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
                reference="mean3",
            )
            for model in models
        ]),
        axis=0,
    )
    return pd.Series(
        predictions,
        index=index24["event_id"].astype(str),
    )


def _metric_row(model, predictions, y, races, baseline_b1, baseline_huber, scope):
    predictions = np.asarray(predictions, dtype=float)
    y = np.asarray(y, dtype=float)
    races = np.asarray(races, dtype=str)
    n = int(np.isfinite(y).sum())
    ci_low, ci_high = race_bootstrap_ci(y, predictions, races, n=2000, seed=0)
    vs_b1 = paired_race_bootstrap_diff(
        y,
        predictions,
        baseline_b1,
        races,
        n=2000,
        seed=0,
    )
    vs_huber = paired_race_bootstrap_diff(
        y,
        predictions,
        baseline_huber,
        races,
        n=2000,
        seed=0,
    )
    return {
        "scope": scope,
        "model": model,
        "n": n,
        "mae": mae(y, predictions),
        "mae_ci_low": ci_low,
        "mae_ci_high": ci_high,
        "rmse": rmse(y, predictions),
        "within_0_5_s": within(y, predictions, 0.5),
        "bias": float(np.mean(predictions - y)),
        "paired_vs_B1_mean": vs_b1[0],
        "paired_vs_B1_ci_low": vs_b1[1],
        "paired_vs_B1_ci_high": vs_b1[2],
        "paired_vs_B1_share_better": vs_b1[3],
        "paired_vs_Huber_mean": vs_huber[0],
        "paired_vs_Huber_ci_low": vs_huber[1],
        "paired_vs_Huber_ci_high": vs_huber[2],
        "paired_vs_Huber_share_better": vs_huber[3],
    }


def _git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()


def _save_candidates(
    huber,
    mlp_models,
    event_sequence,
    rnn_models,
    rnn_pre,
    lstm_models,
    lstm_pre,
    y23,
    meta23,
    chosen,
    commit,
):
    MODELS.mkdir(parents=True, exist_ok=True)
    date = datetime.now(timezone.utc).date().isoformat()
    all_races = sorted(meta23["race_id"].astype(str).unique())
    validation_ids = set(validation_races(set(all_races), "2023", k=5))
    training_races = sorted(set(all_races) - validation_ids)
    X23, _, meta23 = load_event_features("2023", common_only=True)

    def config(name, hyperparameters, features, reference, seeds, races):
        return {
            "name": name,
            "hyperparameters": hyperparameters,
            "features": list(features),
            "target_reference": reference,
            "seeds": list(seeds),
            "training_seasons": ["2023"],
            "training_races": list(races),
            "git_commit": commit,
            "date": date,
        }

    def save(name, model, preprocessor, metadata):
        save_model(model, preprocessor, metadata, MODELS / name)
        loaded = load_model(MODELS / name)
        return loaded

    b1_model = ConstantModel(float(np.median(y23.to_numpy(dtype=float))))
    b1_loaded = save(
        "B1",
        b1_model,
        None,
        config("B1", {"statistic": "2023 common-set target median"}, [], "target delta", [], all_races),
    )

    huber_loaded = save(
        "HuberRidge",
        huber,
        huber.preprocessor,
        config(
            "Huber ridge",
            {"alpha": huber.alpha, "delta": huber.huber_delta},
            X23.columns,
            "target_pace_delta",
            [],
            all_races,
        ),
    )
    mlp_loaded = save(
        "MLP",
        mlp_models,
        mlp_models[0].preprocessor,
        config(
            "MLP",
            {
                "hidden_units": mlp_models[0].hidden_units,
                "weight_decay": mlp_models[0].weight_decay,
                "learning_rate": mlp_models[0].learning_rate,
                "batch_size": mlp_models[0].batch_size,
                "max_epochs": mlp_models[0].max_epochs,
                "patience": mlp_models[0].patience,
                "delta": mlp_models[0].delta,
            },
            X23.columns,
            "target_pace_delta",
            [model.seed for model in mlp_models],
            training_races,
        ),
    )
    event_ridge = event_sequence["ridge"]
    event_features = [
        f"history_lap_{lap}_{feature}"
        for lap in range(1, 6)
        for feature in STEP_NAMES
    ] + [
        f"context_{index}"
        for index in range(event_sequence["X_ctx23"].shape[1])
    ]
    e1_loaded = save(
        "E1_event_ridge",
        event_ridge,
        None,
        config(
            "E1 event ridge",
            {"alpha": event_ridge.alpha},
            event_features,
            "target_pace_delta",
            [],
            all_races,
        ),
    )
    e2_loaded = save(
        "E2_event_lstm",
        event_sequence["lstm_models"],
        event_sequence["lstm_preprocessor"],
        config(
            "E2 event LSTM",
            {
                "hidden_units": event_sequence["lstm_models"][0].hidden_units,
                "weight_decay": event_sequence["lstm_models"][0].weight_decay,
                "loss_type": event_sequence["lstm_models"][0].loss_type,
                "max_epochs": event_sequence["lstm_models"][0].max_epochs,
                "patience": event_sequence["lstm_models"][0].patience,
            },
            event_features,
            "event-level target_pace_delta",
            [model.seed for model in event_sequence["lstm_models"]],
            training_races,
        ),
    )
    rnn_loaded = save(
        "RNN_V4_rollout",
        rnn_models,
        rnn_pre,
        config(
            "RNN V4 rollout",
            {
                "hidden_units": rnn_models[0].hidden_units,
                "weight_decay": rnn_models[0].weight_decay,
                "loss_type": rnn_models[0].loss_type,
                "reference": "mean3",
                "rebound_weight": 10.0,
            },
            STEP_NAMES + CONTEXT_NAMES,
            "mean3",
            [model.seed for model in rnn_models],
            training_races,
        ),
    )
    lstm_loaded = save(
        "LSTM_V4_rollout",
        lstm_models,
        lstm_pre,
        config(
            "LSTM V4 rollout",
            {
                "hidden_units": lstm_models[0].hidden_units,
                "weight_decay": lstm_models[0].weight_decay,
                "loss_type": lstm_models[0].loss_type,
                "reference": "mean3",
                "rebound_weight": 10.0,
            },
            STEP_NAMES + CONTEXT_NAMES,
            "mean3",
            [model.seed for model in lstm_models],
            training_races,
        ),
    )

    blends = {}
    for blend_name, selected_weight in chosen.items():
        blend_model = WeightedBlendModel(1.0 - selected_weight, selected_weight)
        blends[blend_name] = save(
            blend_name.replace("-", ""),
            blend_model,
            None,
            config(
                blend_name,
                {
                    "ridge_component": "HuberRidge",
                    "sequence_component": (
                        "E2_event_lstm" if blend_name == "BL-E2" else "RNN_V4_rollout"
                    ),
                    "selected_sequence_weight": selected_weight,
                    "component_training_races": {
                        "HuberRidge": all_races,
                        "sequence_component": training_races,
                    },
                },
                ["huber_ridge_prediction", "sequence_model_prediction"],
                "target_pace_delta",
                list(range(5)),
                all_races,
            ),
        )

    X_event24, _, meta24 = load_event_features("2024", common_only=True)
    phase13 = pd.read_csv(RESULTS / "phase13_predictions_setupB.csv").set_index("event_id")
    event_ids24 = meta24["event_id"].astype(str).to_numpy()
    phase13 = phase13.loc[event_ids24]
    X_hist24, X_ctx1_24, X_ctx2_24, _, _, _, _ = load_rollout(
        "2024",
        common_only=True,
    )
    X_ctx24 = np.concatenate([X_ctx1_24, X_ctx2_24], axis=1)
    X_seq24, C_seq24, _, _, _ = load_seq_windows("2024")
    # Each saved candidate is checked against the exact Setup B input/prediction.
    checks = {
        "B1": _max_abs(b1_loaded.predict(X_event24), phase13["B1_median"]),
        "HuberRidge": _max_abs(huber_loaded.predict(X_event24), phase13["huber_ridge"]),
        "MLP": _max_abs(
            mlp_loaded.predict(X_event24),
            np.mean(np.vstack([model.predict(X_event24) for model in mlp_models]), axis=0),
        ),
        "E1_event_ridge": _max_abs(
            e1_loaded.predict(X_hist24, X_ctx24),
            event_sequence["ridge"].predict(X_hist24, X_ctx24),
        ),
        "E2_event_lstm": _max_abs(
            e2_loaded.predict(X_hist24, X_ctx24),
            np.mean(np.vstack([
                model.predict(X_hist24, X_ctx24)
                for model in event_sequence["lstm_models"]
            ]), axis=0),
        ),
    }
    e2_by_id = _aligned_predictions(
        event_sequence["index24"]["event_id"],
        event_sequence["lstm_predictions"],
        event_ids24,
    )
    checks["BL-E2"] = _max_abs(
        blends["BL-E2"].predict(
            phase13["huber_ridge"].to_numpy(dtype=float),
            e2_by_id.to_numpy(dtype=float),
        ),
        (
            (1.0 - chosen["BL-E2"]) * phase13["huber_ridge"].to_numpy(dtype=float)
            + chosen["BL-E2"] * e2_by_id.to_numpy(dtype=float)
        ),
    )
    checks["BL-RNN"] = _max_abs(
        blends["BL-RNN"].predict(
            phase13["huber_ridge"].to_numpy(dtype=float),
            phase13["rnn_variant"].to_numpy(dtype=float),
        ),
        (
            (1.0 - chosen["BL-RNN"]) * phase13["huber_ridge"].to_numpy(dtype=float)
            + chosen["BL-RNN"] * phase13["rnn_variant"].to_numpy(dtype=float)
        ),
    )
    if not isinstance(mlp_loaded, AveragingEnsemble):
        raise TypeError("Saved 5-seed MLP did not reload as an averaging ensemble.")
    if not isinstance(e2_loaded, AveragingEnsemble):
        raise TypeError("Saved 5-seed E2 model did not reload as an averaging ensemble.")
    for label, saved, original, preprocessor in (
        (
            "RNN_V4_rollout",
            rnn_loaded,
            rnn_models,
            rnn_pre,
        ),
        (
            "LSTM_V4_rollout",
            lstm_loaded,
            lstm_models,
            lstm_pre,
        ),
    ):
        if not isinstance(saved, AveragingEnsemble):
            raise TypeError(f"Saved {label} did not reload as an averaging ensemble.")
        expected_lap_predictions = np.mean(
            np.vstack([model.predict(X_seq24, C_seq24) for model in original]),
            axis=0,
        )
        actual_lap_predictions = saved.predict(X_seq24, C_seq24)
        checks[f"{label} per-lap"] = _max_abs(
            actual_lap_predictions,
            expected_lap_predictions,
        )
        original_rollout = np.mean(
            np.vstack([
                rollout(
                    model,
                    preprocessor,
                    X_hist24,
                    X_ctx1_24,
                    X_ctx2_24,
                    {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
                    reference="mean3",
                )
                for model in original
            ]),
            axis=0,
        )
        saved_rollout = np.mean(
            np.vstack([
                rollout(
                    model,
                    saved.members[index],
                    X_hist24,
                    X_ctx1_24,
                    X_ctx2_24,
                    {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
                    reference="mean3",
                )
                for index, model in enumerate(saved.members)
            ]),
            axis=0,
        )
        checks[f"{label} event"] = _max_abs(saved_rollout, original_rollout)

    for label, error in checks.items():
        if error > 1e-12:
            raise AssertionError(f"Saved {label} predictions differ by {error:.3e}.")
    return checks


def main():
    commit = _git_commit()
    (
        huber,
        mlp_models,
        mlp_predictions24,
        b1_value,
        X23,
        y23,
        meta23,
        X24,
        y24,
        meta24,
    ) = fit_event_models()
    huber_predictions24 = huber.predict(X24)
    event_sequence = fit_event_sequence_models()
    rnn_models, rnn_pre, seq24, ctx24, _, _ = train_rnn_v4()
    lstm_models, lstm_pre, _, _, _, _ = train_lstm_v4()

    hist24, ctx124, ctx224, _, _, _, rollout_index24 = load_rollout(
        "2024",
        common_only=True,
    )
    rnn_predictions24 = np.mean(
        np.vstack([
            rollout(
                model,
                rnn_pre,
                hist24,
                ctx124,
                ctx224,
                {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
                reference="mean3",
            )
            for model in rnn_models
        ]),
        axis=0,
    )
    lstm_predictions24 = np.mean(
        np.vstack([
            rollout(
                model,
                lstm_pre,
                hist24,
                ctx124,
                ctx224,
                {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
                reference="mean3",
            )
            for model in lstm_models
        ]),
        axis=0,
    )

    validation = _train_validation_predictions()
    selection_rows = []
    selection = {}
    for blend_name, sequence_name in (("BL-E2", "event_lstm"), ("BL-RNN", "rnn")):
        rows, chosen_weight = _choose_weight(
            validation["y"],
            validation["huber"],
            validation[sequence_name],
        )
        selection[blend_name] = chosen_weight
        for row in rows:
            weight = row["weight"]
            sequence24 = (
                event_sequence["lstm_predictions"]
                if blend_name == "BL-E2"
                else rnn_predictions24
            )
            ids = (
                event_sequence["index24"]["event_id"]
                if blend_name == "BL-E2"
                else rollout_index24["event_id"]
            )
            aligned_seq = _aligned_predictions(ids, sequence24, meta24["event_id"])
            aligned_huber = _aligned_predictions(meta24["event_id"], huber_predictions24, meta24["event_id"])
            blend24 = (1.0 - weight) * aligned_huber.to_numpy() + weight * aligned_seq.to_numpy()
            ci = race_bootstrap_ci(y24, blend24, meta24["race_id"], n=2000, seed=0)
            vs_huber = paired_race_bootstrap_diff(
                y24,
                blend24,
                aligned_huber,
                meta24["race_id"],
                n=2000,
                seed=0,
            )
            baseline_b1_24 = np.full(len(y24), b1_value, dtype=float)
            vs_b1 = paired_race_bootstrap_diff(
                y24,
                blend24,
                baseline_b1_24,
                meta24["race_id"],
                n=2000,
                seed=0,
            )
            selection_rows.append({
                "blend": blend_name,
                "sequence_weight": weight,
                "validation_mae_2023_last5": row["validation_mae"],
                "chosen_weight": weight == chosen_weight,
                "mae_2024": mae(y24, blend24),
                "mae_2024_ci_low": ci[0],
                "mae_2024_ci_high": ci[1],
                "paired_vs_huber_mean": vs_huber[0],
                "paired_vs_huber_ci_low": vs_huber[1],
                "paired_vs_huber_ci_high": vs_huber[2],
                "paired_vs_huber_share_better": vs_huber[3],
                "paired_vs_B1_mean": vs_b1[0],
                "paired_vs_B1_ci_low": vs_b1[1],
                "paired_vs_B1_ci_high": vs_b1[2],
                "paired_vs_B1_share_better": vs_b1[3],
            })
    blends_df = pd.DataFrame(selection_rows)
    blends_df.to_csv(RESULTS / "phase14_blends.csv", index=False)

    phase13 = pd.read_csv(RESULTS / "phase13_predictions_setupB.csv")
    if phase13["event_id"].astype(str).tolist() != meta24["event_id"].astype(str).tolist():
        phase13 = phase13.set_index("event_id").loc[meta24["event_id"].astype(str)].reset_index()
    full_predictions = {
        "B1": phase13["B1_median"].to_numpy(dtype=float),
        "Huber ridge": phase13["huber_ridge"].to_numpy(dtype=float),
        "MLP": phase13["mlp"].to_numpy(dtype=float),
        "E1 event ridge": phase13["event_sequence_ridge"].to_numpy(dtype=float),
        "E2 event LSTM": phase13["event_sequence_lstm"].to_numpy(dtype=float),
        "RNN V4 rollout": phase13["rnn_variant"].to_numpy(dtype=float),
        "LSTM V4 rollout": phase13["lstm_v4"].to_numpy(dtype=float),
    }
    blend_predictions = {}
    for name, sequence in (
        ("BL-E2", full_predictions["E2 event LSTM"]),
        ("BL-RNN", full_predictions["RNN V4 rollout"]),
    ):
        weight = selection[name]
        blend_predictions[name] = (
            (1.0 - weight) * full_predictions["Huber ridge"]
            + weight * sequence
        )

    no_mandate_rnn = _fit_no_mandate_rnn()
    no_mandate_rnn = no_mandate_rnn.reindex(meta24["event_id"].astype(str))
    if no_mandate_rnn.isna().any():
        raise ValueError("No-mandate RNN retraining did not predict every 2024 common event.")
    no_mandate_predictions = dict(full_predictions)
    no_mandate_predictions["RNN V4 rollout"] = no_mandate_rnn.to_numpy(dtype=float)
    no_mandate_predictions["BL-RNN"] = (
        (1.0 - selection["BL-RNN"]) * full_predictions["Huber ridge"]
        + selection["BL-RNN"] * no_mandate_predictions["RNN V4 rollout"]
    )
    no_mandate_predictions["BL-E2"] = blend_predictions["BL-E2"]

    all_ids = set(meta24["event_id"].astype(str))
    no_mandate_ids = set(pd.read_csv(
        ROOT / "data" / "manifests" / "common_eval_events_2024_no_qatar.csv",
        usecols=["event_id"],
    )["event_id"].astype(str))
    if not no_mandate_ids.issubset(all_ids):
        raise ValueError("The no-mandated evaluation manifest is not a subset of 2024 Setup B.")
    rows = []
    model_names = [
        "B1", "Huber ridge", "MLP", "E1 event ridge", "E2 event LSTM",
        "RNN V4 rollout", "LSTM V4 rollout", "BL-E2", "BL-RNN",
    ]
    for scope, selected_ids, prediction_source in (
        ("with_mandated_limit_races", all_ids, full_predictions),
        ("without_mandated_limit_races", no_mandate_ids, no_mandate_predictions),
    ):
        positions = np.array([
            index for index, event_id in enumerate(meta24["event_id"].astype(str))
            if event_id in selected_ids
        ], dtype=int)
        y = y24.to_numpy(dtype=float)[positions]
        races = meta24["race_id"].astype(str).to_numpy()[positions]
        baseline_b1 = prediction_source["B1"][positions]
        baseline_huber = prediction_source["Huber ridge"][positions]
        for model in model_names:
            rows.append(_metric_row(
                model,
                prediction_source.get(model, blend_predictions.get(model))[positions],
                y,
                races,
                baseline_b1,
                baseline_huber,
                scope,
            ))
    comparison_df = pd.DataFrame(rows)
    comparison_df.to_csv(RESULTS / "phase14_comparison.csv", index=False)

    # Save the selected 2023-trained candidates and verify exact Setup B reloads.
    model_checks = _save_candidates(
        huber,
        mlp_models,
        event_sequence,
        rnn_models,
        rnn_pre,
        lstm_models,
        lstm_pre,
        y23,
        meta23,
        selection,
        commit,
    )

    # The pre-registered freeze decision uses only 2023 validation MAEs.
    validation_maes = {}
    blend_val_rows = blends_df.loc[blends_df["chosen_weight"]].set_index("blend")
    for blend_name in ("BL-E2", "BL-RNN"):
        validation_maes[blend_name] = float(
            blend_val_rows.loc[blend_name, "validation_mae_2023_last5"]
        )
    best_blend = min(validation_maes, key=validation_maes.get)
    headline = "HuberRidge"
    if (
        selection[best_blend] > 0
        and validation_maes[best_blend] <= validation["huber_mae"] - 0.01
    ):
        headline = best_blend

    configs = {}
    for path in MODELS.glob("*/config.json"):
        configs[path.parent.name] = json.loads(path.read_text(encoding="utf-8"))
    headline_key = headline.replace("-", "") if headline.startswith("BL-") else headline
    role_map = {
        headline_key: "headline",
        "B1": "reference",
        "MLP": "comparison",
        "E2_event_lstm": "comparison",
        "RNN_V4_rollout": "comparison",
        "LSTM_V4_rollout": "comparison",
    }
    if headline_key != "HuberRidge":
        role_map["HuberRidge"] = "comparison"
    proposal_models = []
    for name, role in role_map.items():
        saved = configs[name]
        proposal_models.append({
            "name": saved["name"],
            "role": role,
            "hyperparameters": saved["hyperparameters"],
            "features": saved["features"],
            "target_reference": saved["target_reference"],
            "seeds": saved["seeds"],
            "saved_setupB_model": f"models/setupB/{name}",
            "git_commit": commit,
            "retraining_for_2025_backtest": (
                "Train on 2023 + 2024, early stopping on the last 5 races of "
                "2024, with the same hyperparameters and seeds."
                if name != "B1"
                else "Recompute the median baseline on 2023 + 2024; early stopping is not applicable."
            ),
        })

    manifest = json.loads((ROOT / "configs" / "split_manifest.json").read_text(encoding="utf-8"))
    proposal = {
        "proposal_only": True,
        "headline_model": headline,
        "reference_model": "B1",
        "carried_for_comparison": [
            "MLP",
            "E2_event_lstm",
            "RNN_V4_rollout",
            "LSTM_V4_rollout",
        ],
        "selection_rule": {
            "blend_2023_validation_mae": validation_maes,
            "huber_ridge_2023_validation_mae": validation["huber_mae"],
            "best_blend": best_blend,
            "chosen_weights": selection,
            "required_improvement_s": 0.01,
            "rule_applied": (
                f"{headline} selected because only 2023 validation was used; "
                f"the best blend had w={selection[best_blend]:.1f} and validation MAE "
                f"{validation_maes[best_blend]:.6f} s versus Huber ridge "
                f"{validation['huber_mae']:.6f} s."
                if headline != "HuberRidge"
                else (
                    f"Huber ridge selected because the best blend ({best_blend}, "
                    f"w={selection[best_blend]:.1f}) did not beat Huber ridge by at "
                    "least 0.01 s with a positive weight on 2023 validation."
                )
            ),
        },
        "models": proposal_models,
        "rules": [
            manifest["rules"][1],
            "2026 is scored once, only after the student writes exactly: open 2026.",
        ],
    }
    PROPOSAL_PATH.write_text(
        json.dumps(proposal, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    report_lines = [
        "# Phase 14: X-Ray Fix-ups, Saved Models, Blend Test and Freeze Proposal",
        "",
        "## Part 0 — Phase 13.5 fix-ups",
        "",
        "The PyTorch reference CSV is now generated by `compare_with_torch()` and includes a measured row for every hidden/cell/output result and every gradient tensor.",
        "",
        "The original nonzero 2024 reproduction gaps had two causes: Phase 13.5 used Huber α=10 rather than the selected α=100, and Phase 13 wrote rollout predictions positionally instead of joining by event ID. The selected ridge hyperparameter and the prediction assignment are corrected; the table below is the post-fix exact reproduction check.",
        "",
        "Rebuilt last-pre-stop-lap sensitivity changed `previous_mean_pace` by exactly +0.5/3 s per event, verified against the shared feature builder.",
        "",
        pd.read_csv(RESULTS / "phase13_5_prediction_match.csv").to_string(index=False),
        "",
        "Saved Setup B round-trip maximum absolute prediction differences (required <= 1e-12):",
        "",
        pd.DataFrame([
            {"candidate": name, "max_abs_difference": value}
            for name, value in model_checks.items()
        ]).to_string(index=False),
        "",
        "## Part 2 — pre-registered blend test",
        "",
        f"2023 held-out races: {', '.join(validation['heldout_races'])}. Huber ridge validation MAE: {validation['huber_mae']:.6f} s.",
        "",
        blends_df.to_string(index=False),
        "",
        "Chosen weights (MAE ties within 0.005 s resolved to the smaller weight):",
        "",
        f"- BL-E2: w={selection['BL-E2']:.1f}",
        f"- BL-RNN: w={selection['BL-RNN']:.1f}",
        "",
        "## Part 3 — 2024 comparison, with mandated-limit races",
        "",
        comparison_df.loc[
            comparison_df["scope"].eq("with_mandated_limit_races")
        ].to_string(index=False),
        "",
        "## Part 3 — 2024 comparison, without mandated-limit races",
        "",
        comparison_df.loc[
            comparison_df["scope"].eq("without_mandated_limit_races")
        ].to_string(index=False),
        "",
        "The 2024 no-mandated manifest contains no additional mandated-limit removals; the RNN V4 and BL-RNN rows use the retrained no-Qatar sequence model from the Phase 13.1 Part 4 protocol. Other models are the same as full, as specified.",
        "",
        "## Part 4 — freeze proposal",
        "",
        f"Rule application: Huber ridge 2023 validation MAE was {validation['huber_mae']:.6f} s. The lower-validation blend was {best_blend} at w={selection[best_blend]:.1f}, MAE {validation_maes[best_blend]:.6f} s. "
        + (
            "It beat Huber ridge by at least 0.01 s with nonzero weight, so it is the proposed headline."
            if headline != "HuberRidge"
            else "It did not satisfy both the nonzero-weight and 0.01 s improvement conditions, so Huber ridge remains the proposed headline."
        ),
        "",
        "The 2024 metrics are reported for context and did not influence the choice.",
        "",
        "Proposed frozen set:",
        "",
        pd.DataFrame([
            {
                "name": item["name"],
                "role": item["role"],
                "saved_model": item["saved_setupB_model"],
                "seeds": item["seeds"],
            }
            for item in proposal_models
        ]).to_string(index=False),
        "",
        "The project has built a leak-checked pipeline from historical lap data to event-level post-stop pace predictions, tested recurrent models against independent numerical references, and compared them fairly against a robust ridge baseline. The current evidence supports carrying the sequence models for comparison while freezing only the model that clears the pre-registered validation rule.",
        "",
    ]
    REPORT.write_text("\n".join(report_lines), encoding="utf-8")

    print("2023 validation MAE: Huber ridge={:.6f}; BL-E2={:.6f}; BL-RNN={:.6f}".format(
        validation["huber_mae"],
        validation_maes["BL-E2"],
        validation_maes["BL-RNN"],
    ))
    print(f"Chosen weights: BL-E2={selection['BL-E2']:.1f}, BL-RNN={selection['BL-RNN']:.1f}")
    print(f"Headline proposal: {headline}")
    print(f"Saved-model checks: {max(model_checks.values()):.3e} maximum absolute difference")
    print("Phase 14 outputs generated.")


if __name__ == "__main__":
    main()
