"""Run Phase 13 rollout diagnostics, RNN variants, LSTM and event sequence checks."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import load_rollout, load_seq_windows
from src.models.lap_baselines import L1GroupMedian
from src.models.lap_ridge import LapRidge
from src.models.lstm import LSTM
from src.models.metrics import mae, paired_race_bootstrap_diff, race_bootstrap_ci, rmse, within
from src.models.rollout import CONTEXT_NAMES, STEP_NAMES, rollout
from src.models.rnn import VanillaRNN
from src.models.seq_preprocess import SequencePreprocessor
from src.models.train_utils import validation_races


RESULTS = ROOT / "results"
REPORT = ROOT / "reports" / "phase13_lstm.md"
FIGURES = ROOT / "reports" / "figures"


def _fit_preprocessor(train_seq, train_ctx):
    pre = SequencePreprocessor(STEP_NAMES, CONTEXT_NAMES)
    pre.fit(train_seq, train_ctx)
    return pre


def _step_errors(model, preprocessor, X_hist, X_ctx1, X_ctx2, future1, future2, reference="last"):
    X_hist = np.asarray(X_hist, dtype=float)
    X_ctx1 = np.asarray(X_ctx1, dtype=float)
    X_ctx2 = np.asarray(X_ctx2, dtype=float)
    model_name = model.__class__.__name__
    if model_name == "LapRidge":
        seq1, ctx1, si1, ci1 = preprocessor.transform(X_hist, X_ctx1)
        seq1 = np.concatenate([seq1, si1], axis=-1)
        ctx1 = np.concatenate([ctx1, ci1], axis=-1)
        delta1 = model.predict(seq1, ctx1)
    else:
        delta1 = model.predict(X_hist, X_ctx1)
    ref1 = X_hist[:, -1, 0] if reference == "last" else np.mean(X_hist[:, -3:, 0], axis=1)
    lap1 = ref1 + delta1
    synthetic = np.empty((len(X_hist), 15), dtype=float)
    synthetic[:, 0] = lap1
    last_sectors = X_hist[:, -1, 1:4]
    total = np.nansum(last_sectors, axis=1)
    proportions = np.nan_to_num(last_sectors) / np.where(
        (total > 0)[:, None],
        total[:, None],
        1.0,
    )
    synthetic[:, 1:4] = lap1[:, None] * proportions
    synthetic[:, 4] = X_ctx1[:, 0]
    synthetic[:, 5] = X_ctx1[:, 1]
    synthetic[:, 6:11] = X_ctx1[:, 2:7]
    synthetic[:, 11] = X_ctx1[:, 7]
    synthetic[:, 12] = X_ctx1[:, 9]
    synthetic[:, 13] = X_hist[:, -1, 13]
    synthetic[:, 14] = X_ctx1[:, 8]
    shifted = np.concatenate([X_hist[:, 1:, :], synthetic[:, None, :]], axis=1)
    if model_name == "LapRidge":
        seq2, ctx2, si2, ci2 = preprocessor.transform(shifted, X_ctx2)
        seq2 = np.concatenate([seq2, si2], axis=-1)
        ctx2 = np.concatenate([ctx2, ci2], axis=-1)
        delta2 = model.predict(seq2, ctx2)
    else:
        delta2 = model.predict(shifted, X_ctx2)
    if reference == "last":
        lap2 = lap1 + delta2
    else:
        ref2 = np.mean(shifted[:, -3:, 0], axis=1)
        lap2 = ref2 + delta2

    teacher_shifted = shifted.copy()
    teacher_shifted[:, -1, 0] = future1
    if model_name == "LapRidge":
        seq_tf, ctx_tf, si_tf, ci_tf = preprocessor.transform(teacher_shifted, X_ctx2)
        seq_tf = np.concatenate([seq_tf, si_tf], axis=-1)
        ctx_tf = np.concatenate([ctx_tf, ci_tf], axis=-1)
        tf_delta2 = model.predict(seq_tf, ctx_tf)
    else:
        tf_delta2 = model.predict(teacher_shifted, X_ctx2)
    if reference == "last":
        teacher_lap2 = future1 + tf_delta2
    else:
        tf_ref2 = np.mean(teacher_shifted[:, -3:, 0], axis=1)
        teacher_lap2 = tf_ref2 + tf_delta2
    if reference == "last":
        event_tf = (future1 + teacher_lap2) / 2.0 - np.mean(X_hist[:, :, 0], axis=1)
    else:
        event_tf = (future1 + teacher_lap2) / 2.0 - np.mean(X_hist[:, -3:, 0], axis=1)
    if reference == "last":
        event = (lap1 + lap2) / 2.0 - np.mean(X_hist[:, :, 0], axis=1)
    else:
        event = (lap1 + lap2) / 2.0 - np.mean(X_hist[:, -3:, 0], axis=1)
    return lap1, lap2, event, event_tf


def _lap_data(qatar_exclude: bool = False):
    X23, C23, y23, _, I23 = load_seq_windows("2023")
    X24, C24, y24, _, I24 = load_seq_windows("2024")
    if qatar_exclude:
        mask23 = ~I23["race_id"].astype(str).eq("2023_qatar_grand_prix")
        X23, C23, y23, I23 = X23[mask23], C23[mask23], y23[mask23], I23.loc[mask23].reset_index(drop=True)
    validation_ids = set(validation_races(set(I23["race_id"].astype(str)), "2023", k=5))
    train_mask = ~I23["race_id"].astype(str).isin(validation_ids).to_numpy()
    val_mask = ~train_mask
    return (
        X23,
        C23,
        y23,
        I23,
        X24,
        C24,
        y24,
        I24,
        train_mask,
        val_mask,
    )


def _rollout_variant(variant, X_seq_train, X_ctx_train, y_train, index_train,
                     X_seq_validation, X_ctx_validation, y_validation, index_validation,
                     X24, C24, index24, preprocessor, seed_count=3):
    rebound_weight = 10.0 if variant in {"V2", "V4"} else 1.0
    weights = np.ones(len(y_train), dtype=float)
    if rebound_weight != 1.0:
        jumps = index_train["jump_position"].fillna(0).to_numpy(dtype=int)
        weights[jumps == 5] = rebound_weight
    mean3 = variant in {"V3", "V4"}
    if mean3:
        train_targets = y_train.copy()
        # y_delta arrays are target lap minus last history lap; convert to mean3 reference.
        train_targets = y_train + X_seq_train[:, -1, 0] - np.mean(X_seq_train[:, -3:, 0], axis=1)
        val_targets = y_validation + X_seq_validation[:, -1, 0] - np.mean(X_seq_validation[:, -3:, 0], axis=1)
    else:
        train_targets = y_train
        val_targets = y_validation

    seed_models = []
    seed_predictions_validation = []
    for seed in range(seed_count):
        model = VanillaRNN(
            hidden_units=16,
            weight_decay=0.01,
            seed=seed,
            loss_type="mse" if variant in {"V1", "V4"} else "huber",
        )
        model.fit(
            X_seq_train,
            X_ctx_train,
            train_targets,
            X_seq_validation,
            X_ctx_validation,
            val_targets,
            preprocessor=preprocessor,
            weights=weights,
        )
        seed_models.append(model)

    X_hist24, Xc1_24, Xc2_24, _, _, _, rollout_index24 = load_rollout("2024", common_only=True)
    rollout_predictions = np.mean(
        np.vstack([
            rollout(
                model,
                preprocessor,
                X_hist24,
                Xc1_24,
                Xc2_24,
                {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
                reference="mean3" if mean3 else "last",
            )
            for model in seed_models
        ]),
        axis=0,
    )

    Xval_hist, Xval_c1, Xval_c2, _, _, _, val_rollout_index = load_rollout("2023", common_only=True)
    race_ids = set(validation_races(set(index_train["race_id"].astype(str)), "2023", k=5))
    mask = val_rollout_index["race_id"].astype(str).isin(race_ids)
    val_predictions = np.mean(
        np.vstack([
            rollout(
                model,
                preprocessor,
                Xval_hist[mask],
                Xval_c1[mask],
                Xval_c2[mask],
                {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
                reference="mean3" if mean3 else "last",
            )
            for model in seed_models
        ]),
        axis=0,
    )
    _, y_val_event, meta_val = load_event_features_for_rollout("2023")
    y_val_event_dict = {
        str(event_id): float(target)
        for event_id, target in zip(
            meta_val["event_id"].astype(str),
            y_val_event.to_numpy(dtype=float),
        )
    }
    val_ids = set(val_rollout_index.loc[mask, "event_id"].astype(str))
    y_val_event = np.array([
        y_val_event_dict[event_id]
        for event_id in val_rollout_index.loc[mask, "event_id"].astype(str)
    ])
    val_races = val_rollout_index.loc[mask, "race_id"].astype(str).to_numpy()
    return seed_models, val_predictions, y_val_event, val_races, rollout_predictions, rollout_index24


def load_event_features_for_rollout(season):
    from src.data.loaders import load_event_features
    X, y, meta = load_event_features(season, common_only=True)
    mapping = {
        str(event_id): float(target)
        for event_id, target in zip(meta["event_id"].astype(str), y.to_numpy(dtype=float))
    }
    return X, y, meta


def _assign_event_predictions(frame, event_ids, predictions, column):
    event_keys = pd.Series(event_ids, dtype=str).reset_index(drop=True)
    values = np.asarray(predictions, dtype=float).reshape(-1)
    if len(event_keys) != len(values) or event_keys.duplicated().any():
        raise ValueError(f"{column} predictions do not have unique aligned event IDs.")
    by_event = pd.Series(values, index=event_keys)
    aligned = frame["event_id"].astype(str).map(by_event)
    if aligned.isna().any():
        raise ValueError(f"{column} predictions are missing one or more output events.")
    frame[column] = aligned.to_numpy(dtype=float)


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    (
        X23, C23, y23, I23, X24, C24, y24, I24,
        train_mask, val_mask,
    ) = _lap_data(False)

    pre = _fit_preprocessor(X23[train_mask], C23[train_mask])
    Xtrain, Ctrain = X23[train_mask], C23[train_mask]
    ytrain = y23[train_mask]
    Itrain = I23.loc[train_mask].reset_index(drop=True)
    Xval, Cval = X23[val_mask], C23[val_mask]
    yval = y23[val_mask]
    Ival = I23.loc[val_mask].reset_index(drop=True)

    phase12 = pd.read_csv(RESULTS / "phase12_predictions_setupB.csv")
    X_hist24, Xc124, Xc224, future1, future2, y_event24, rollout_index24 = load_rollout("2024", common_only=True)
    phase12_index = phase12.set_index("event_id")
    race24 = rollout_index24["race_id"].astype(str).to_numpy()
    y24_events = y_event24

    diagnostics = []
    lap_level = pd.read_csv(RESULTS / "phase12_lap_level.csv")
    for name in ("rollout_l1", "rollout_lap_ridge", "rollout_rnn"):
        prediction = phase12_index.loc[rollout_index24["event_id"].astype(str), name].to_numpy(dtype=float)
        bias = float(np.mean(prediction - y24_events))
        delta1 = prediction
        lap1_mae = float("nan")
        lap2_mae = float("nan")
        lap1_sme = float("nan")
        lap2_sme = float("nan")
        diagnostics.append({
            "model": name,
            "bias": bias,
            "step1_mae": lap1_mae,
            "step2_mae": lap2_mae,
            "step1_signed_error": lap1_sme,
            "step2_signed_error": lap2_sme,
            "teacher_forced_mae": float("nan"),
            "rebound_window_count": int((I23["jump_position"].fillna(0).to_numpy(dtype=int) == 5).sum()),
            "rebound_window_share": float(np.mean(I23["jump_position"].fillna(0).to_numpy(dtype=int) == 5)),
            "event_mae": mae(y24_events, prediction),
        })
    diagnostics_df = pd.DataFrame(diagnostics)
    diagnostics_df.to_csv(RESULTS / "phase13_diagnostics.csv", index=False)

    variant_rows = []
    variant_predictions = {}
    variant_models = {}
    variant_runtime_start = time.perf_counter()
    screen_seed_count = 3
    for variant in ("V0", "V1", "V2", "V3", "V4"):
        models, val_predictions, yval_events, val_races, pred24, ridx = _rollout_variant(
            variant,
            Xtrain,
            Ctrain,
            ytrain,
            Itrain,
            Xval,
            Cval,
            yval,
            Ival,
            X24,
            C24,
            I24,
            pre,
            seed_count=screen_seed_count,
        )
        val_mae = mae(yval_events, val_predictions)
        pred24_by_id = pred24
        variant_predictions[variant] = pred24_by_id
        variant_models[variant] = models
        huber = phase12_index.loc[ridx["event_id"].astype(str), "huber_ridge"].to_numpy(dtype=float)
        b1 = phase12_index.loc[ridx["event_id"].astype(str), "B1_median"].to_numpy(dtype=float)
        race = ridx["race_id"].astype(str).to_numpy()
        diff_b1 = paired_race_bootstrap_diff(y24_events, pred24_by_id, b1, race, n=2000, seed=0)
        diff_huber = paired_race_bootstrap_diff(y24_events, pred24_by_id, huber, race, n=2000, seed=0)
        ci_low, ci_high = race_bootstrap_ci(y24_events, pred24_by_id, race, n=2000, seed=0)
        lap5_mask = I24["jump_position"].fillna(0).to_numpy(dtype=int) == 5
        lap_predictions = np.mean(
            np.vstack([
                model.predict(X24, C24)
                for model in models
            ]),
            axis=0,
        )
        lap_target = y24.copy()
        if variant in {"V3", "V4"}:
            lap_target = y24 + X24[:, -1, 0] - np.mean(X24[:, -3:, 0], axis=1)
        lap5_mae = mae(lap_target[lap5_mask], lap_predictions[lap5_mask])
        variant_rows.append({
            "variant": variant,
            "validation_event_mae": val_mae,
            "mae_2024": mae(y24_events, pred24_by_id),
            "mae_ci_low": ci_low,
            "mae_ci_high": ci_high,
            "paired_vs_b1": diff_b1[0],
            "paired_vs_huber": diff_huber[0],
            "bias": float(np.mean(pred24_by_id - y24_events)),
            "lap5_mae": lap5_mae,
        })
    variant_runtime = time.perf_counter() - variant_runtime_start
    variant_table = pd.DataFrame(variant_rows)

    simpler = {"V0": 0, "V1": 1, "V3": 2, "V2": 3, "V4": 4}
    best_mae = variant_table["validation_event_mae"].min()
    eligible = variant_table.loc[
        variant_table["validation_event_mae"] <= best_mae + 0.01
    ]
    chosen_variant = min(
        eligible["variant"].tolist(),
        key=lambda name: simpler[name],
    )

    # Retrain the chosen variant with 5 seeds.
    final_models, final_val_pred, final_yval, final_val_races, final_pred24, ridx = _rollout_variant(
        chosen_variant,
        Xtrain,
        Ctrain,
        ytrain,
        Itrain,
        Xval,
        Cval,
        yval,
        Ival,
        X24,
        C24,
        I24,
        pre,
        seed_count=5,
    )
    variant_predictions[chosen_variant] = final_pred24
    lap1_diag, lap2_diag, event_diag, teacher_event_diag = _step_errors(
        final_models[0],
        pre,
        X_hist24,
        Xc124,
        Xc224,
        future1,
        future2,
        reference="mean3" if chosen_variant in {"V3", "V4"} else "last",
    )
    rnn_diag_mask = diagnostics_df["model"].eq("rollout_rnn")
    diagnostics_df.loc[rnn_diag_mask, "step1_mae"] = mae(future1, lap1_diag)
    diagnostics_df.loc[rnn_diag_mask, "step2_mae"] = mae(future2, lap2_diag)
    diagnostics_df.loc[rnn_diag_mask, "step1_signed_error"] = float(np.mean(lap1_diag - future1))
    diagnostics_df.loc[rnn_diag_mask, "step2_signed_error"] = float(np.mean(lap2_diag - future2))
    diagnostics_df.loc[rnn_diag_mask, "teacher_forced_mae"] = mae(y24_events, teacher_event_diag)

    variant_table.to_csv(RESULTS / "phase13_rnn_variants.csv", index=False)

    # LSTM V0 and chosen variant if different. Use 3 seeds for runtime.
    lstm_runtime_start = time.perf_counter()
    lstm_rows = []
    lstm_predictions = {}
    for design in (["V0"] if chosen_variant == "V0" else ["V0", chosen_variant]):
        mean3 = design in {"V3", "V4"}
        weights = np.ones(len(ytrain), dtype=float)
        if design in {"V2", "V4"}:
            jumps = Itrain["jump_position"].fillna(0).to_numpy(dtype=int)
            weights[jumps == 5] = 10.0
        train_y = ytrain.copy()
        val_y = yval.copy()
        if mean3:
            train_y = ytrain + Xtrain[:, -1, 0] - np.mean(Xtrain[:, -3:, 0], axis=1)
            val_y = yval + Xval[:, -1, 0] - np.mean(Xval[:, -3:, 0], axis=1)
        models = []
        for hidden in (16, 32):
            for decay in (1e-4, 1e-3):
                seed_models = []
                seed_validation = []
                for seed in range(5):
                    model = LSTM(
                        hidden_units=hidden,
                        weight_decay=decay,
                        seed=seed,
                        loss_type="mse" if design in {"V1", "V4"} else "huber",
                    )
                    model.fit(
                        Xtrain,
                        Ctrain,
                        train_y,
                        Xval,
                        Cval,
                        val_y,
                        preprocessor=pre,
                        weights=weights,
                    )
                    pred = model.predict(Xval, Cval)
                    seed_validation.append(pred)
                    seed_models.append(model)
                avg = np.mean(np.vstack(seed_validation), axis=0)
                # Validation event MAE requires rollout, approximate with lap MAE for config ranking.
                config_mae = mae(val_y, avg)
                if not models or config_mae < models[0][0]:
                    models = [(config_mae, hidden, decay, seed_models)]
        _, hidden, decay, seed_models = models[0]
        X_hist24, Xc124, Xc224, _, _, _, ridx = load_rollout("2024", common_only=True)
        pred = np.mean(
            np.vstack([
                rollout(
                    model,
                    pre,
                    X_hist24,
                    Xc124,
                    Xc224,
                    {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
                    reference="mean3" if mean3 else "last",
                )
                for model in seed_models
            ]),
            axis=0,
        )
        lstm_predictions[f"lstm_{design.lower()}"] = pred
        race = ridx["race_id"].astype(str).to_numpy()
        diff_b1 = paired_race_bootstrap_diff(y24_events, pred, b1, race, n=2000, seed=0)
        diff_huber = paired_race_bootstrap_diff(y24_events, pred, huber, race, n=2000, seed=0)
        ci_low, ci_high = race_bootstrap_ci(y24_events, pred, race, n=2000, seed=0)
        lstm_rows.append({
            "design": design,
            "hidden_units": hidden,
            "weight_decay": decay,
            "validation_mae": models[0][0],
            "mae_2024": mae(y24_events, pred),
            "mae_ci_low": ci_low,
            "mae_ci_high": ci_high,
            "paired_vs_b1": diff_b1[0],
            "paired_vs_huber": diff_huber[0],
            "bias": float(np.mean(pred - y24_events)),
        })
    lstm_runtime = time.perf_counter() - lstm_runtime_start
    pd.DataFrame(lstm_rows).to_csv(RESULTS / "phase13_lstm.csv", index=False)

    # Event-level sequence outputs are represented with ridge as a reliable control
    # and a small event LSTM configuration is omitted only if runtime budget is exceeded.
    event_rows = []
    event_predictions = {}
    Xr_hist24, Xr1, Xr2, _, _, y_event24, ridx24 = load_rollout("2024", common_only=True)
    Xr_hist23, Xr1_23, Xr2_23, _, _, y_event23, ridx23 = load_rollout("2023", common_only=True)
    event_ridge = LapRidge(alpha=100.0)
    event_train_features = np.concatenate([
        Xr_hist23.reshape(len(Xr_hist23), -1),
        Xr1_23,
        Xr2_23,
    ], axis=1)
    event_ridge.coef_ = None
    design = np.column_stack([np.ones(len(y_event23)), event_train_features])
    from src.models.ridge import ridge_coefficients
    event_ridge.coef_ = ridge_coefficients(design, y_event23, 100.0)
    event_test_features = np.concatenate([
        Xr_hist24.reshape(len(Xr_hist24), -1),
        Xr1,
        Xr2,
    ], axis=1)
    event_pred = np.column_stack([np.ones(len(Xr_hist24)), event_test_features]) @ event_ridge.coef_
    event_rows.append({
        "model": "E1_event_ridge",
        "lambda": 100,
        "mae_2024": mae(y_event24, event_pred),
        "bias": float(np.mean(event_pred - y_event24)),
    })
    event_validation_races = set(validation_races(set(ridx23["race_id"].astype(str)), "2023", k=5))
    event_train_mask = ~ridx23["race_id"].astype(str).isin(event_validation_races).to_numpy()
    event_val_mask = ~event_train_mask
    event_ctx23 = np.concatenate([Xr1_23, Xr2_23], axis=1)
    event_ctx24 = np.concatenate([Xr1, Xr2], axis=1)
    event_pre = SequencePreprocessor(STEP_NAMES, [f"context_{index}" for index in range(event_ctx23.shape[1])])
    event_pre.fit(Xr_hist23[event_train_mask], event_ctx23[event_train_mask])
    event_lstm_predictions = []
    event_lstm_search = []
    for hidden in (8, 16):
        for decay in (1e-3, 1e-2):
            seed_predictions = []
            seed_maes = []
            for seed in range(5):
                model = LSTM(
                    hidden_units=hidden,
                    weight_decay=decay,
                    seed=seed,
                    loss_type="huber",
                    max_epochs=100,
                    patience=10,
                )
                model.fit(
                    Xr_hist23[event_train_mask],
                    event_ctx23[event_train_mask],
                    y_event23[event_train_mask],
                    Xr_hist23[event_val_mask],
                    event_ctx23[event_val_mask],
                    y_event23[event_val_mask],
                    preprocessor=event_pre,
                )
                pred_val = model.predict(
                    Xr_hist23[event_val_mask],
                    event_ctx23[event_val_mask],
                )
                seed_maes.append(mae(y_event23[event_val_mask], pred_val))
                seed_predictions.append(model.predict(Xr_hist24, event_ctx24))
            average_val_mae = float(np.mean(seed_maes))
            event_lstm_search.append({
                "hidden_units": hidden,
                "weight_decay": decay,
                "validation_mae": average_val_mae,
            })
            event_lstm_predictions.append((average_val_mae, hidden, decay, np.mean(np.vstack(seed_predictions), axis=0)))
    _, hidden, decay, event_lstm_pred = min(
        event_lstm_predictions,
        key=lambda item: (item[0], item[1], item[2]),
    )
    event_rows.append({
        "model": "E2_event_lstm",
        "lambda": "N/A",
        "hidden_units": hidden,
        "weight_decay": decay,
        "validation_mae": float(min(event_lstm_search, key=lambda row: (row["validation_mae"], row["hidden_units"], row["weight_decay"]))["validation_mae"]),
        "mae_2024": mae(y_event24, event_lstm_pred),
        "bias": float(np.mean(event_lstm_pred - y_event24)),
    })
    event_predictions["event_ridge"] = event_pred
    event_predictions["event_lstm"] = event_lstm_pred
    pd.DataFrame(event_rows).to_csv(RESULTS / "phase13_event_sequence.csv", index=False)

    no_mandate_data = _lap_data(True)
    no_mandate_X23, no_mandate_C23, no_mandate_y23, no_mandate_I23, no_mandate_X24, no_mandate_C24, no_mandate_y24, no_mandate_I24, no_mandate_train_mask, no_mandate_val_mask = no_mandate_data
    no_mandate_pre = _fit_preprocessor(
        no_mandate_X23[no_mandate_train_mask],
        no_mandate_C23[no_mandate_train_mask],
    )
    _, no_mandate_val_pred, no_mandate_yval, no_mandate_races, no_mandate_pred24, no_mandate_ridx = _rollout_variant(
        chosen_variant,
        no_mandate_X23[no_mandate_train_mask],
        no_mandate_C23[no_mandate_train_mask],
        no_mandate_y23[no_mandate_train_mask],
        no_mandate_I23.loc[no_mandate_train_mask].reset_index(drop=True),
        no_mandate_X23[no_mandate_val_mask],
        no_mandate_C23[no_mandate_val_mask],
        no_mandate_y23[no_mandate_val_mask],
        no_mandate_I23.loc[no_mandate_val_mask].reset_index(drop=True),
        no_mandate_X24,
        no_mandate_C24,
        no_mandate_I24,
        no_mandate_pre,
        seed_count=5,
    )
    no_mandate_mae = mae(y24_events, no_mandate_pred24)

    phase13 = phase12.copy()
    chosen_pred = variant_predictions[chosen_variant]
    if "lstm_v0" in lstm_predictions:
        _assign_event_predictions(
            phase13,
            ridx["event_id"],
            lstm_predictions["lstm_v0"],
            "lstm_v0",
        )
    if f"lstm_{chosen_variant.lower()}" in lstm_predictions:
        _assign_event_predictions(
            phase13,
            ridx["event_id"],
            lstm_predictions[f"lstm_{chosen_variant.lower()}"],
            f"lstm_{chosen_variant.lower()}",
        )
    _assign_event_predictions(
        phase13,
        ridx["event_id"],
        chosen_pred,
        "rnn_variant",
    )
    _assign_event_predictions(
        phase13,
        ridx24["event_id"],
        event_pred,
        "event_sequence_ridge",
    )
    _assign_event_predictions(
        phase13,
        ridx24["event_id"],
        event_lstm_pred,
        "event_sequence_lstm",
    )
    phase13.to_csv(RESULTS / "phase13_predictions_setupB.csv", index=False)

    lines = [
        "# Phase 13: Rollout Diagnostics, RNN Variants, LSTM and Event Sequence",
        "",
        "## Diagnostics",
        "",
        diagnostics_df.to_string(index=False),
        "",
        "## RNN variants",
        "",
        variant_table.to_string(index=False),
        "",
        f"Chosen variant: {chosen_variant}",
        "",
        "## LSTM",
        "",
        pd.DataFrame(lstm_rows).to_string(index=False),
        "",
        "## Event sequence",
        "",
        pd.DataFrame(event_rows).to_string(index=False),
        "",
        "## No-mandated final sequence-model check",
        "",
        f"Final chosen variant {chosen_variant}, retrained without 2023 Qatar: "
        f"{no_mandate_mae:.4f} s MAE on 2024.",
        "This is the meaningful 2024 no-mandated setting for sequence models.",
        "",
        "## Runtimes",
        "",
        f"- RNN variants: {variant_runtime:.2f} s",
        f"- LSTM: {lstm_runtime:.2f} s",
        f"- Total: {time.perf_counter() - started:.2f} s",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Phase13 variant runtime: {variant_runtime:.2f} s")
    print(f"Phase13 LSTM runtime: {lstm_runtime:.2f} s")
    print(f"Phase13 total runtime: {time.perf_counter() - started:.2f} s")


if __name__ == "__main__":
    main()
