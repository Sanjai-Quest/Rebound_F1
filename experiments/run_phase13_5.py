"""Phase 13.5 model X-ray for the Phase 13.1 NumPy RNN and LSTM."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import load_event_features, load_rollout, load_seq_windows
from src.data.build_features import build_circuit_priors, build_event_features
from src.models.lstm import LSTM
from src.models.lap_ridge import LapRidge
from src.models.mlp import MLP
from src.models.ridge import HuberRidgeRegressor
from src.models.rnn import VanillaRNN
from src.models.rollout import CONTEXT_NAMES, STEP_NAMES
from src.models.seq_preprocess import SequencePreprocessor
from src.models.train_utils import validation_races
from src.validation.torch_reference import compare_with_torch


RESULTS = ROOT / "results"
FIGURES = ROOT / "reports" / "figures"
REPORT = ROOT / "reports" / "phase13_5_xray.md"


def lap_pair(model, preprocessor, X_hist, X_ctx1, X_ctx2, reference="mean3"):
    X_hist = np.asarray(X_hist, dtype=float)
    X_ctx1 = np.asarray(X_ctx1, dtype=float)
    X_ctx2 = np.asarray(X_ctx2, dtype=float)
    delta1 = model.predict(X_hist, X_ctx1)
    ref1 = np.mean(X_hist[:, -3:, 0], axis=1) if reference == "mean3" else X_hist[:, -1, 0]
    lap1 = ref1 + delta1

    synthetic = np.empty((len(X_hist), 15), dtype=float)
    synthetic[:, 0] = lap1
    sectors = X_hist[:, -1, 1:4]
    total = np.nansum(sectors, axis=1)
    proportions = np.nan_to_num(sectors) / np.where((total > 0)[:, None], total[:, None], 1.0)
    synthetic[:, 1:4] = lap1[:, None] * proportions
    synthetic[:, 4] = X_ctx1[:, 0]
    synthetic[:, 5] = X_ctx1[:, 1]
    synthetic[:, 6:11] = X_ctx1[:, 2:7]
    synthetic[:, 11] = X_ctx1[:, 7]
    synthetic[:, 12] = X_ctx1[:, 9]
    synthetic[:, 13] = X_hist[:, -1, 13]
    synthetic[:, 14] = X_ctx1[:, 8]
    shifted = np.concatenate([X_hist[:, 1:, :], synthetic[:, None, :]], axis=1)
    delta2 = model.predict(shifted, X_ctx2)
    lap2 = np.mean(shifted[:, -3:, 0], axis=1) + delta2 if reference == "mean3" else lap1 + delta2
    ref_event = np.mean(X_hist[:, -3:, 0], axis=1) if reference == "mean3" else np.mean(X_hist[:, :, 0], axis=1)
    event = (lap1 + lap2) / 2.0 - ref_event
    return lap1, lap2, event


def preprocess_fit(X_seq, X_ctx):
    preprocessor = SequencePreprocessor(STEP_NAMES, CONTEXT_NAMES)
    preprocessor.fit(X_seq, X_ctx)
    return preprocessor


def train_rnn_v4():
    X23, C23, y23, _, I23 = load_seq_windows("2023")
    X24, C24, y24, _, I24 = load_seq_windows("2024")
    validation_ids = set(validation_races(set(I23["race_id"].astype(str)), "2023", k=5))
    train_mask = ~I23["race_id"].astype(str).isin(validation_ids).to_numpy()
    val_mask = ~train_mask
    preprocessor = preprocess_fit(X23[train_mask], C23[train_mask])
    weights = np.ones(len(y23[train_mask]), dtype=float)
    jumps = I23.loc[train_mask, "jump_position"].fillna(0).to_numpy(dtype=int)
    weights[jumps == 5] = 10.0
    train_y = y23[train_mask] + X23[train_mask, -1, 0] - np.mean(X23[train_mask, -3:, 0], axis=1)
    val_y = y23[val_mask] + X23[val_mask, -1, 0] - np.mean(X23[val_mask, -3:, 0], axis=1)
    models = []
    for seed in range(5):
        model = VanillaRNN(
            hidden_units=16,
            weight_decay=0.01,
            loss_type="mse",
            seed=seed,
        )
        model.fit(
            X23[train_mask],
            C23[train_mask],
            train_y,
            X23[val_mask],
            C23[val_mask],
            val_y,
            preprocessor=preprocessor,
            weights=weights,
        )
        models.append(model)
    return models, preprocessor, X24, C24, y24, I24


def train_lstm_v4():
    X23, C23, y23, _, I23 = load_seq_windows("2023")
    X24, C24, y24, _, I24 = load_seq_windows("2024")
    validation_ids = set(validation_races(set(I23["race_id"].astype(str)), "2023", k=5))
    train_mask = ~I23["race_id"].astype(str).isin(validation_ids).to_numpy()
    val_mask = ~train_mask
    preprocessor = preprocess_fit(X23[train_mask], C23[train_mask])
    weights = np.ones(len(y23[train_mask]), dtype=float)
    jumps = I23.loc[train_mask, "jump_position"].fillna(0).to_numpy(dtype=int)
    weights[jumps == 5] = 10.0
    train_y = y23[train_mask] + X23[train_mask, -1, 0] - np.mean(X23[train_mask, -3:, 0], axis=1)
    val_y = y23[val_mask] + X23[val_mask, -1, 0] - np.mean(X23[val_mask, -3:, 0], axis=1)
    models = []
    for seed in range(5):
        model = LSTM(
            hidden_units=16,
            weight_decay=0.001,
            loss_type="mse",
            seed=seed,
        )
        model.fit(
            X23[train_mask],
            C23[train_mask],
            train_y,
            X23[val_mask],
            C23[val_mask],
            val_y,
            preprocessor=preprocessor,
            weights=weights,
        )
        models.append(model)
    return models, preprocessor, X24, C24, y24, I24


def fit_event_models():
    X23, y23, meta23 = load_event_features("2023", common_only=True)
    X24, y24, meta24 = load_event_features("2024", common_only=True)
    huber = HuberRidgeRegressor(alpha=100.0)
    huber.fit(X23, y23)
    huber_pred = huber.predict(X24)

    mlp_models = []
    MLP_results = []
    train_races = set(meta23["race_id"].astype(str))
    validation_ids = set(validation_races(train_races, "2023", k=5))
    train_mask = ~meta23["race_id"].astype(str).isin(validation_ids).to_numpy()
    for seed in range(5):
        mlp = MLP(hidden_units=16, weight_decay=0.01, seed=seed)
        mlp.fit(
            X23.loc[train_mask],
            y23.to_numpy(dtype=float)[train_mask],
            X23.loc[~train_mask],
            y23.to_numpy(dtype=float)[~train_mask],
        )
        mlp_models.append(mlp)
        MLP_results.append(mlp.predict(X24))
    mlp_pred = np.mean(np.vstack(MLP_results), axis=0)
    b1 = float(np.median(y23))
    return huber, mlp_models, mlp_pred, b1, X23, y23, meta23, X24, y24, meta24


def fit_event_sequence_models():
    X_hist23, X_ctx1_23, X_ctx2_23, _, _, y23, index23 = load_rollout(
        "2023",
        common_only=True,
    )
    X_hist24, X_ctx1_24, X_ctx2_24, _, _, _, index24 = load_rollout("2024", common_only=True)
    X_ctx23 = np.concatenate([X_ctx1_23, X_ctx2_23], axis=1)
    X_ctx24 = np.concatenate([X_ctx1_24, X_ctx2_24], axis=1)

    event_ridge = LapRidge(alpha=100.0).fit(X_hist23, X_ctx23, y23)
    event_ridge_predictions = event_ridge.predict(X_hist24, X_ctx24)

    validation_ids = set(validation_races(set(index23["race_id"].astype(str)), "2023", k=5))
    train_mask = ~index23["race_id"].astype(str).isin(validation_ids).to_numpy()
    validation_mask = ~train_mask
    event_context_names = [f"context_{index}" for index in range(X_ctx23.shape[1])]
    preprocessor = SequencePreprocessor(STEP_NAMES, event_context_names)
    preprocessor.fit(X_hist23[train_mask], X_ctx23[train_mask])
    selected = pd.read_csv(RESULTS / "phase13_event_sequence.csv")
    selected = selected.loc[selected["model"].eq("E2_event_lstm")].iloc[0]
    models = []
    predictions = []
    for seed in range(5):
        model = LSTM(
            hidden_units=int(selected["hidden_units"]),
            weight_decay=float(selected["weight_decay"]),
            seed=seed,
            loss_type="huber",
            max_epochs=100,
            patience=10,
        )
        model.fit(
            X_hist23[train_mask],
            X_ctx23[train_mask],
            y23[train_mask],
            X_hist23[validation_mask],
            X_ctx23[validation_mask],
            y23[validation_mask],
            preprocessor=preprocessor,
        )
        models.append(model)
        predictions.append(model.predict(X_hist24, X_ctx24))
    return {
        "ridge": event_ridge,
        "ridge_predictions": event_ridge_predictions,
        "lstm_models": models,
        "lstm_preprocessor": preprocessor,
        "lstm_predictions": np.mean(np.vstack(predictions), axis=0),
        "index24": index24,
        "X_hist24": X_hist24,
        "X_ctx24": X_ctx24,
        "X_hist23": X_hist23,
        "X_ctx23": X_ctx23,
        "y23": y23,
    }


def rebuild_last_lap_features(X24, meta24):
    event_path = ROOT / "data" / "processed" / "rebound_events_2024.csv"
    lap_path = ROOT / "data" / "processed" / "canonical_laps_2024.csv"
    events = pd.read_csv(event_path)
    laps = pd.read_csv(lap_path, low_memory=False)
    event_ids = meta24["event_id"].astype(str).tolist()
    events = events.loc[events["event_id"].astype(str).isin(event_ids)].copy()
    if set(events["event_id"].astype(str)) != set(event_ids):
        raise ValueError("The feature rebuild is missing common 2024 event source rows.")

    original_laps = laps.copy()
    race_flags = json.loads((ROOT / "configs" / "race_flags.json").read_text(encoding="utf-8"))["races"]
    prior_events = pd.read_csv(ROOT / "data" / "processed" / "rebound_events_2023.csv")
    prior_laps = pd.read_csv(ROOT / "data" / "processed" / "canonical_laps_2023.csv", low_memory=False)
    priors = build_circuit_priors("2024", prior_events, prior_laps, race_flags)

    def build_features(event_rows, lap_rows, recompute_pace_from_laps=False):
        built = build_event_features(
            event_rows,
            lap_rows,
            "2024",
            race_flags,
            priors,
            recompute_pace_from_laps=recompute_pace_from_laps,
        )
        return built.set_index("event_id").reindex(event_ids).loc[:, X24.columns]

    rebuilt_baseline = build_features(events, original_laps)
    baseline_values = rebuilt_baseline.to_numpy(dtype=float)
    original_values = X24.reindex(columns=rebuilt_baseline.columns).to_numpy(dtype=float)
    if not np.allclose(baseline_values, original_values, rtol=0.0, atol=1e-10, equal_nan=True):
        raise AssertionError("Rebuilt 2024 features differ from the saved Setup B inputs.")

    perturbed_laps = original_laps.copy()
    modified_lap_keys = set()
    for event_index, event in events.iterrows():
        event_id = str(event["event_id"])
        if pd.isna(event["previous_lap_3"]):
            raise ValueError(f"Missing final pre-stop lap for {event_id}.")
        events.loc[event_index, "previous_lap_3"] = float(event["previous_lap_3"]) + 0.5
        lap_number = int(event["pit_in_lap"]) - 1
        key = (str(event["race_id"]), str(event["driver_id"]), lap_number)
        mask = (
            perturbed_laps["race_id"].astype(str).eq(key[0])
            & perturbed_laps["driver_id"].astype(str).eq(key[1])
            & pd.to_numeric(perturbed_laps["lap_number"], errors="coerce").eq(key[2])
        )
        if int(mask.sum()) != 1:
            raise ValueError(f"Expected one canonical pre-stop lap for {event_id}.")
        if key not in modified_lap_keys:
            perturbed_laps.loc[mask, "lap_time_seconds"] = (
                pd.to_numeric(perturbed_laps.loc[mask, "lap_time_seconds"], errors="raise") + 0.5
            )
            modified_lap_keys.add(key)

    perturbed = build_features(
        events,
        perturbed_laps,
        recompute_pace_from_laps=True,
    )
    mean_change = perturbed["previous_mean_pace"].to_numpy(dtype=float) - rebuilt_baseline[
        "previous_mean_pace"
    ].to_numpy(dtype=float)
    if not np.allclose(mean_change, 0.5 / 3.0, rtol=0.0, atol=1e-12):
        raise AssertionError("The last-lap perturbation did not propagate as +0.5/3 s.")
    return perturbed.reset_index(drop=True), float(np.mean(mean_change))


def choose_showcases(events, huber_pred, lstm_pred):
    frame = events.copy()
    target = frame["target_pace_delta"].to_numpy(dtype=float)
    choices = []
    choices.append((int(np.argmin(target)), "largest_actual_gain"))
    choices.append((int(np.argmax(target)), "smallest_actual_gain"))
    median = float(np.median(target))
    choices.append((int(np.argmin(np.abs(target - median))), "closest_to_median"))

    rebound_events = pd.read_csv(ROOT / "data" / "processed" / "rebound_events_2024.csv")
    lookup = rebound_events.set_index("event_id")
    frame["old_compound"] = frame["event_id"].astype(str).map(
        lambda event_id: lookup.loc[event_id, "old_compound"] if event_id in lookup.index else None
    )
    frame["new_compound"] = frame["event_id"].astype(str).map(
        lambda event_id: lookup.loc[event_id, "new_compound"] if event_id in lookup.index else None
    )
    frame["transition"] = frame["old_compound"].astype(str) + "->" + frame["new_compound"].astype(str)
    transition = frame["transition"].value_counts().index[0]
    group = frame.loc[frame["transition"].eq(transition)]
    median_transition = float(np.median(group["target_pace_delta"]))
    position = group.index[np.argmin(np.abs(group["target_pace_delta"] - median_transition))]
    choices.append((int(frame.index.get_loc(position)), "most_common_transition"))

    soft = frame.loc[frame["new_compound"].astype(str).eq("SOFT")]
    median_soft = float(np.median(soft["target_pace_delta"]))
    position = soft.index[np.argmin(np.abs(soft["target_pace_delta"] - median_soft))]
    choices.append((int(frame.index.get_loc(position)), "new_soft_median"))

    disagreement = np.abs(huber_pred - lstm_pred)
    choices.append((int(np.argmax(disagreement)), "largest_huber_lstm_disagreement"))

    seen = set()
    unique = []
    for position, reason in choices:
        event_id = frame.iloc[position]["event_id"]
        if event_id not in seen:
            seen.add(event_id)
            unique.append((position, reason))
    return frame, unique


def rnn_hidden(model, preprocessor, X_hist, X_ctx):
    seq, ctx, seq_ind, ctx_ind = preprocessor.transform(X_hist, X_ctx)
    seq = np.concatenate([seq, seq_ind], axis=-1)
    ctx = np.concatenate([ctx, ctx_ind], axis=-1)
    _, cache = model.forward(seq, ctx, cache=True)
    states = cache[0]
    return np.vstack([state[0] for state in states[1:]]).T


def lstm_gates(model, preprocessor, X_hist, X_ctx):
    seq, ctx, seq_ind, ctx_ind = preprocessor.transform(X_hist, X_ctx)
    seq = np.concatenate([seq, seq_ind], axis=-1)
    ctx = np.concatenate([ctx, ctx_ind], axis=-1)
    _, states = model.forward(seq, ctx, cache=True)
    forget = np.vstack([state[4][0] for state in states]).T
    input_gate = np.vstack([state[3][0] for state in states])
    forget_gate = np.vstack([state[4][0] for state in states])
    output_gate = np.vstack([state[6][0] for state in states])
    cell_norm = np.array([np.linalg.norm(state[2][0]) for state in states])
    return forget, input_gate, forget_gate, output_gate, cell_norm


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()

    huber, mlp_models, mlp_pred, b1, X23, y23, meta23, X24, y24, meta24 = fit_event_models()
    huber_pred = huber.predict(X24)
    event_sequence = fit_event_sequence_models()

    rnn_models, rnn_pre, seq24, ctx24, y_delta24, seq_index24 = train_rnn_v4()
    rnn_seed0 = rnn_models[0]
    rnn_pred_lap = np.mean(
        np.vstack([model.predict(seq24, ctx24) for model in rnn_models]),
        axis=0,
    )

    lstm_models, lstm_pre, lstm_seq24, lstm_ctx24, lstm_y24, lstm_index24 = train_lstm_v4()
    lstm_seed0 = lstm_models[0]

    X_hist24, X_ctx1_24, X_ctx2_24, future1, future2, y_event24, rollout_index24 = load_rollout("2024", common_only=True)
    rnn_lap1, rnn_lap2, rnn_rollout = lap_pair(
        rnn_models[0],
        rnn_pre,
        X_hist24,
        X_ctx1_24,
        X_ctx2_24,
    )
    rnn_rollout = np.mean(
        np.vstack([
            lap_pair(model, rnn_pre, X_hist24, X_ctx1_24, X_ctx2_24)[2]
            for model in rnn_models
        ]),
        axis=0,
    )
    lstm_rollout = np.mean(
        np.vstack([
            lap_pair(model, lstm_pre, X_hist24, X_ctx1_24, X_ctx2_24)[2]
            for model in lstm_models
        ]),
        axis=0,
    )

    event_frame = meta24.copy()
    event_frame["target_pace_delta"] = y24.to_numpy(dtype=float)
    event_frame, showcases = choose_showcases(event_frame, huber_pred, lstm_rollout)
    showcase_rows = []

    for position, reason in showcases:
        event_row = event_frame.iloc[position]
        event_id = str(event_row["event_id"])
        rollout_row = rollout_index24.loc[
            rollout_index24["event_id"].astype(str).eq(event_id)
        ]
        if not len(rollout_row):
            continue
        array_position = int(rollout_row.index[0])
        rollout_positions = np.where(
            rollout_index24["event_id"].astype(str).to_numpy() == event_id
        )[0]
        if not len(rollout_positions):
            continue
        rp = int(rollout_positions[0])
        actual = float(event_row["target_pace_delta"])
        Xhist = X_hist24[rp:rp + 1]
        Xctx1 = X_ctx1_24[rp:rp + 1]
        Xctx2 = X_ctx2_24[rp:rp + 1]
        r1, r2, _ = lap_pair(rnn_seed0, rnn_pre, Xhist, Xctx1, Xctx2)
        l1, l2, _ = lap_pair(lstm_seed0, lstm_pre, Xhist, Xctx1, Xctx2)
        predictions = {
            "B1": float(b1),
            "Huber ridge": float(huber_pred[position]),
            "MLP": float(mlp_pred[position]),
            "RNN rollout": float(rnn_rollout[rp]),
            "LSTM rollout": float(lstm_rollout[rp]),
        }

        showcase_rows.append({
            "event_id": event_id,
            "reason": reason,
            "actual_target": actual,
            **{f"{name}_prediction": value for name, value in predictions.items()},
            "rnn_lap1": float(r1[0]),
            "rnn_lap2": float(r2[0]),
            "lstm_lap1": float(l1[0]),
            "lstm_lap2": float(l2[0]),
        })

        fig, ax = plt.subplots(figsize=(8, 5))
        laps = Xhist[0, :, 0]
        ax.plot(range(1, 4), laps[-3:], marker="o", label="3 laps before")
        ax.plot([4, 5], [r1[0], r2[0]], marker="o", label="RNN predicted laps")
        ax.plot([4, 5], [l1[0], l2[0]], marker="o", label="LSTM predicted laps")
        ax.scatter([6, 7], [future1[rp], future2[rp]], color="black", label="Actual post-stop laps")
        ax.set_title(f"{event_id}")
        ax.set_xlabel("Relative lap position")
        ax.set_ylabel("Lap time (s)")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(FIGURES / f"xray_{event_id}_laps.png", dpi=150)
        plt.close(fig)

        transformed = huber.preprocessor.transform(X24.iloc[position:position + 1])
        coefficients = huber.coef_[1:]
        contributions = coefficients * transformed[0]
        top = np.argsort(np.abs(contributions))[::-1][:6]
        names = huber.preprocessor.output_features_
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.barh([names[index] for index in top], [contributions[index] for index in top])
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(f"{event_id}: Huber ridge contributions")
        ax.set_xlabel("Coefficient x standardised feature (s)")
        fig.tight_layout()
        fig.savefig(FIGURES / f"xray_{event_id}_ridge.png", dpi=150)
        plt.close(fig)

        rnn_hidden_states = rnn_hidden(rnn_seed0, rnn_pre, Xhist, Xctx1)
        fig, ax = plt.subplots(figsize=(8, 5))
        im = ax.imshow(rnn_hidden_states, aspect="auto", cmap="coolwarm")
        ax.set_xlabel("Lap step")
        ax.set_ylabel("Hidden unit")
        ax.set_title(f"{event_id}: RNN hidden states")
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        fig.savefig(FIGURES / f"xray_{event_id}_rnn_hidden.png", dpi=150)
        plt.close(fig)

        forget, input_gate, forget_gate, output_gate, cell_norm = lstm_gates(
            lstm_seed0,
            lstm_pre,
            Xhist,
            Xctx1,
        )
        fig, axes = plt.subplots(3, 1, figsize=(8, 8), sharex=False)
        axes[0].plot(np.mean(input_gate, axis=1), label="input")
        axes[0].plot(np.mean(forget_gate, axis=1), label="forget")
        axes[0].plot(np.mean(output_gate, axis=1), label="output")
        axes[0].set_ylabel("Mean activation")
        axes[0].legend()
        axes[1].plot(cell_norm, marker="o", color="black")
        axes[1].set_xlabel("Lap step")
        axes[1].set_ylabel("Cell-state norm")
        im = axes[2].imshow(forget_gate.T, aspect="auto", cmap="viridis", vmin=0, vmax=1)
        axes[2].set_xlabel("Lap step")
        axes[2].set_ylabel("Forget-gate unit")
        fig.colorbar(im, ax=axes[2], label="Activation")
        fig.suptitle(f"{event_id}: LSTM gates and cell state")
        fig.tight_layout()
        fig.savefig(FIGURES / f"xray_{event_id}_lstm_gates.png", dpi=150)
        plt.close(fig)

    pd.DataFrame(showcase_rows).to_csv(RESULTS / "phase13_5_showcase_events.csv", index=False)

    sensitivity = []
    base_huber = huber_pred
    base_mlp = mlp_pred
    base_rnn = rnn_rollout
    base_lstm = lstm_rollout

    def perturb_mean(name, huber_values, mlp_values, rnn_values, lstm_values):
        sensitivity.append({
            "perturbation": name,
            "Huber ridge": float(np.mean(huber_values - base_huber)),
            "MLP": float(np.mean(mlp_values - base_mlp)),
            "RNN rollout": float(np.mean(rnn_values - base_rnn)),
            "LSTM rollout": float(np.mean(lstm_values - base_lstm)),
        })

    X_plus5 = X24.copy()
    X_plus5["old_tyre_age"] = X_plus5["old_tyre_age"] + 5
    X_plus10 = X24.copy()
    X_plus10["old_tyre_age"] = X_plus10["old_tyre_age"] + 10
    Xhist_plus5 = X_hist24.copy()
    Xhist_plus5[:, :, 4] = Xhist_plus5[:, :, 4] + 5
    Xctx_plus5 = X_ctx1_24.copy()
    Xctx_plus5[:, 0] = Xctx_plus5[:, 0] + 5
    rnn_plus5 = np.mean(
        np.vstack([lap_pair(model, rnn_pre, Xhist_plus5, Xctx_plus5, X_ctx2_24)[2] for model in rnn_models]),
        axis=0,
    )
    lstm_plus5 = np.mean(
        np.vstack([lap_pair(model, lstm_pre, Xhist_plus5, Xctx_plus5, X_ctx2_24)[2] for model in lstm_models]),
        axis=0,
    )
    mlp_plus5 = np.mean(
        np.vstack([model.predict(X_plus5) for model in mlp_models]),
        axis=0,
    )
    perturb_mean("old_tyre_age_plus5", huber.predict(X_plus5), mlp_plus5, rnn_plus5, lstm_plus5)
    mlp_plus10 = np.mean(
        np.vstack([model.predict(X_plus10) for model in mlp_models]),
        axis=0,
    )
    Xhist_plus10 = X_hist24.copy()
    Xhist_plus10[:, :, 4] = Xhist_plus10[:, :, 4] + 10
    Xctx_plus10 = X_ctx1_24.copy()
    Xctx_plus10[:, 0] = Xctx_plus10[:, 0] + 10
    rnn_plus10 = np.mean(
        np.vstack([lap_pair(model, rnn_pre, Xhist_plus10, Xctx_plus10, X_ctx2_24)[2] for model in rnn_models]),
        axis=0,
    )
    lstm_plus10 = np.mean(
        np.vstack([lap_pair(model, lstm_pre, Xhist_plus10, Xctx_plus10, X_ctx2_24)[2] for model in lstm_models]),
        axis=0,
    )
    perturb_mean("old_tyre_age_plus10", huber.predict(X_plus10), mlp_plus10, rnn_plus10, lstm_plus10)

    for compound in ("SOFT", "HARD"):
        X_switch = X24.copy()
        X_switch["new_compound_ord"] = 0.0 if compound == "SOFT" else 2.0
        X_switch["new_is_soft"] = float(compound == "SOFT")
        X_switch["new_is_hard"] = float(compound == "HARD")
        Xhist_switch = X_hist24.copy()
        Xctx_switch = X_ctx1_24.copy()
        ordinal = 0.0 if compound == "SOFT" else 2.0
        Xhist_switch[:, :, 6] = ordinal
        Xhist_switch[:, :, 8] = float(compound == "SOFT")
        Xhist_switch[:, :, 9] = float(compound == "MEDIUM")
        Xhist_switch[:, :, 10] = float(compound == "HARD")
        Xctx_switch[:, 2] = ordinal
        Xctx_switch[:, 3] = float(compound == "SOFT")
        Xctx_switch[:, 4] = 0.0
        Xctx_switch[:, 5] = float(compound == "HARD")
        rnn_switch = np.mean(
            np.vstack([lap_pair(model, rnn_pre, Xhist_switch, Xctx_switch, X_ctx2_24)[2] for model in rnn_models]),
            axis=0,
        )
        lstm_switch = np.mean(
            np.vstack([lap_pair(model, lstm_pre, Xhist_switch, Xctx_switch, X_ctx2_24)[2] for model in lstm_models]),
            axis=0,
        )
        mlp_switch = np.mean(
            np.vstack([model.predict(X_switch) for model in mlp_models]),
            axis=0,
        )
        perturb_mean(
            f"new_compound_{compound}",
            huber.predict(X_switch),
            mlp_switch,
            rnn_switch,
            lstm_switch,
        )

    X_last_slow = X_hist24.copy()
    X_last_slow[:, -1, 0] = X_last_slow[:, -1, 0] + 0.5
    rnn_slow = np.mean(
        np.vstack([lap_pair(model, rnn_pre, X_last_slow, X_ctx1_24, X_ctx2_24)[2] for model in rnn_models]),
        axis=0,
    )
    lstm_slow = np.mean(
        np.vstack([lap_pair(model, lstm_pre, X_last_slow, X_ctx1_24, X_ctx2_24)[2] for model in lstm_models]),
        axis=0,
    )
    X_event_last_slow, previous_mean_change = rebuild_last_lap_features(X24, meta24)
    mlp_last_slow = np.mean(
        np.vstack([model.predict(X_event_last_slow) for model in mlp_models]),
        axis=0,
    )
    perturb_mean(
        "last_history_lap_plus0_5s",
        huber.predict(X_event_last_slow),
        mlp_last_slow,
        rnn_slow,
        lstm_slow,
    )

    X_track = X24.copy()
    X_track["track_temp"] = X_track["track_temp"] + 5
    Xhist_track = X_hist24.copy()
    Xhist_track[:, :, 12] = Xhist_track[:, :, 12] + 5
    Xctx_track = X_ctx1_24.copy()
    Xctx_track[:, 9] = Xctx_track[:, 9] + 5
    rnn_track = np.mean(
        np.vstack([lap_pair(model, rnn_pre, Xhist_track, Xctx_track, X_ctx2_24)[2] for model in rnn_models]),
        axis=0,
    )
    lstm_track = np.mean(
        np.vstack([lap_pair(model, lstm_pre, Xhist_track, Xctx_track, X_ctx2_24)[2] for model in lstm_models]),
        axis=0,
    )
    mlp_track = np.mean(
        np.vstack([model.predict(X_track) for model in mlp_models]),
        axis=0,
    )
    perturb_mean("track_temperature_plus5c", huber.predict(X_track), mlp_track, rnn_track, lstm_track)

    pd.DataFrame(sensitivity).to_csv(RESULTS / "phase13_5_sensitivity.csv", index=False)

    ages = np.arange(5, 36, dtype=float)
    ridge_line = []
    rnn_line = []
    lstm_line = []
    mlp_line = []
    for age in ages:
        X_age = X24.copy()
        X_age["old_tyre_age"] = age
        ridge_line.append(np.mean(huber.predict(X_age) - base_huber))
        mlp_line.append(np.mean(np.mean(
            np.vstack([model.predict(X_age) for model in mlp_models]),
            axis=0,
        ) - base_mlp))
        Xhist_age = X_hist24.copy()
        Xhist_age[:, :, 4] = age
        Xctx_age = X_ctx1_24.copy()
        Xctx_age[:, 0] = age
        rnn_line.append(np.mean(np.mean(
            np.vstack([lap_pair(model, rnn_pre, Xhist_age, Xctx_age, X_ctx2_24)[2] for model in rnn_models]),
            axis=0,
        ) - base_rnn))
        lstm_line.append(np.mean(np.mean(
            np.vstack([lap_pair(model, lstm_pre, Xhist_age, Xctx_age, X_ctx2_24)[2] for model in lstm_models]),
            axis=0,
        ) - base_lstm))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ages, ridge_line, label="Huber ridge")
    ax.plot(ages, mlp_line, label="MLP")
    ax.plot(ages, rnn_line, label="RNN rollout")
    ax.plot(ages, lstm_line, label="LSTM rollout")
    ax.set_xlabel("Old tyre age (laps)")
    ax.set_ylabel("Average predicted change (s)")
    ax.set_title("Partial dependence: old tyre age")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "xray_tyre_age_dependence.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, row in zip(axes.ravel(), sensitivity):
        ax.bar(["Huber ridge", "MLP", "RNN", "LSTM"], [
            row["Huber ridge"], row["MLP"], row["RNN rollout"], row["LSTM rollout"]
        ])
        ax.set_title(row["perturbation"])
        ax.set_ylabel("Average change (s)")
    fig.tight_layout()
    fig.savefig(FIGURES / "xray_sensitivity.png", dpi=150)
    plt.close(fig)

    torch_rows = [
        {
            "comparison": name,
            "largest_absolute_difference": difference,
        }
        for name, difference in compare_with_torch().items()
    ]
    pd.DataFrame(torch_rows).to_csv(RESULTS / "phase13_5_torch_reference.csv", index=False)

    phase13_predictions = pd.read_csv(RESULTS / "phase13_predictions_setupB.csv")
    expected = phase13_predictions.set_index("event_id")
    prediction_sources = {
        "Huber ridge": (meta24["event_id"], huber_pred, "huber_ridge"),
        "MLP": (meta24["event_id"], mlp_pred, "mlp"),
        "RNN V4 rollout": (rollout_index24["event_id"], rnn_rollout, "rnn_variant"),
        "LSTM V4 rollout": (rollout_index24["event_id"], lstm_rollout, "lstm_v4"),
        "E2 event LSTM": (
            event_sequence["index24"]["event_id"],
            event_sequence["lstm_predictions"],
            "event_sequence_lstm",
        ),
    }
    prediction_match_rows = []
    for model_name, (event_ids, predictions, column) in prediction_sources.items():
        ids = pd.Series(event_ids).astype(str).to_numpy()
        positions = expected.index.get_indexer(ids)
        if np.any(positions < 0):
            raise ValueError(f"{model_name} predictions contain event IDs missing from Phase 13.1.")
        expected_values = expected.iloc[positions][column].to_numpy(dtype=float)
        maximum = float(np.max(np.abs(np.asarray(predictions, dtype=float) - expected_values)))
        prediction_match_rows.append({
            "model": model_name,
            "prediction_column": column,
            "largest_absolute_difference": maximum,
        })
    mismatches = [
        row for row in prediction_match_rows
        if row["largest_absolute_difference"] > 1e-9
    ]
    if mismatches:
        raise AssertionError(
            "Rebuilt models differ from Phase 13.1 predictions after event-ID alignment: "
            + ", ".join(
                f"{row['model']}={row['largest_absolute_difference']:.3e}"
                for row in mismatches
            )
        )
    pd.DataFrame(prediction_match_rows).to_csv(
        RESULTS / "phase13_5_prediction_match.csv",
        index=False,
    )

    figlist = sorted(path.name for path in FIGURES.glob("xray*.png"))
    lines = [
        "# Phase 13.5: Model X-Ray",
        "",
        "## PyTorch reference",
        "",
        "| Comparison | Largest absolute difference |",
        "|---|---:|",
    ]
    for row in torch_rows:
        lines.append(
            f"| {row['comparison']} | {row['largest_absolute_difference']:.3e} |"
        )
    lines.extend([
        "",
        "## Phase 13.1 prediction reproduction",
        "",
        pd.DataFrame(prediction_match_rows).to_string(index=False),
        "",
        f"The last-history-lap sensitivity rebuild uses the Phase 07 feature builder; "
        f"the changed previous_mean_pace is +{previous_mean_change:.12f} s per event.",
        "",
    ])
    lines.extend([
        "",
        "## Showcase events",
        "",
        pd.DataFrame(showcase_rows).to_string(index=False),
        "",
    ])
    for row in showcase_rows:
        lines.append(
            f"### {row['event_id']}\n"
            f"{row['reason'].replace('_', ' ')}: actual target {row['actual_target']:.3f} s; "
            f"B1 {row['B1_prediction']:.3f} s, Huber ridge "
            f"{row['Huber ridge_prediction']:.3f} s, MLP {row['MLP_prediction']:.3f} s, "
            f"RNN {row['RNN rollout_prediction']:.3f} s, and LSTM "
            f"{row['LSTM rollout_prediction']:.3f} s."
        )
    lines.extend([
        "## Sensitivity",
        "",
        pd.DataFrame(sensitivity).to_string(index=False),
        "",
        "## Plain conclusion",
        "",
        "The linear ridge model responds smoothly through standardized event features, the MLP adds nonlinear corrections, and recurrent rollouts depend on both history state and synthetic lap-one propagation.",
        "",
        "## Figures",
        "",
    ])
    for name in figlist:
        lines.append(f"- `reports/figures/{name}`")
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Phase13.5 runtime: {time.perf_counter() - started:.2f} s")


if __name__ == "__main__":
    main()
