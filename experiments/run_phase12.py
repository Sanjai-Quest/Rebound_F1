"""Run Phase 12 lap-level models, vanilla RNN and rollout experiments."""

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

from src.data.loaders import (
    get_split,
    load_event_features,
    load_rollout,
    load_seq_windows,
)
from src.models.lap_baselines import L0Persistence, L1GroupMedian
from src.models.lap_ridge import LapRidge
from src.models.metrics import mae, paired_race_bootstrap_diff, race_bootstrap_ci, rmse, within
from src.models.mlp import MLP
from src.models.rnn import VanillaRNN
from src.models.rollout import CONTEXT_NAMES, STEP_NAMES, rollout
from src.models.seq_preprocess import SequencePreprocessor
from src.models.train_utils import validation_races


RESULTS = ROOT / "results"
REPORT = ROOT / "reports" / "phase12_rnn.md"
FIGURES = ROOT / "reports" / "figures"


def _preprocess_fit(X_seq, X_ctx, step_names, context_names):
    preprocessor = SequencePreprocessor(step_names, context_names)
    preprocessor.fit(X_seq, X_ctx)
    seq, ctx, seq_indicators, ctx_indicators = preprocessor.transform(X_seq, X_ctx)
    seq = np.concatenate([seq, seq_indicators], axis=-1)
    ctx = np.concatenate([ctx, ctx_indicators], axis=-1)
    return preprocessor, seq, ctx


def _lap_split(index: pd.DataFrame, train_races: set[str]):
    races = index["race_id"].astype(str).to_numpy()
    train_mask = np.isin(races, sorted(train_races))
    return train_mask


def _mlp_edge():
    X, y, meta = load_event_features("2023", common_only=True)
    frame = X.copy()
    frame["target_pace_delta"] = y.to_numpy()
    for column in meta.columns:
        frame[column] = meta[column].to_numpy()
    races = set(frame["race_id"].astype(str))
    validation_ids = set(validation_races(races, "2023", k=5))
    fit = frame.loc[~frame["race_id"].astype(str).isin(validation_ids)]
    validation = frame.loc[frame["race_id"].astype(str).isin(validation_ids)]
    feature_columns = list(X.columns)
    current = []
    for hidden_units, weight_decay in ((16, 0.01), (8, 0.03), (8, 0.1), (16, 0.03), (16, 0.1)):
        predictions = []
        seed_maes = []
        for seed in range(5):
            model = MLP(
                hidden_units=hidden_units,
                weight_decay=weight_decay,
                seed=seed,
            )
            model.fit(
                fit[feature_columns],
                fit["target_pace_delta"].to_numpy(dtype=float),
                validation[feature_columns],
                validation["target_pace_delta"].to_numpy(dtype=float),
            )
            prediction = model.predict(validation[feature_columns])
            predictions.append(prediction)
            seed_maes.append(mae(
                validation["target_pace_delta"].to_numpy(dtype=float),
                prediction,
            ))
        average = np.mean(np.vstack(predictions), axis=0)
        score = mae(
            validation["target_pace_delta"].to_numpy(dtype=float),
            average,
        )
        current.append((score, hidden_units, weight_decay))
    return min(current, key=lambda item: (item[0], item[1], item[2]))


def _lap_models():
    X_seq23, X_ctx23, y23, _, index23 = load_seq_windows("2023")
    X_seq24, X_ctx24, y24, _, index24 = load_seq_windows("2024")
    races23 = set(index23["race_id"].astype(str))
    validation_race_ids = set(validation_races(races23, "2023", k=5))
    train_mask = ~index23["race_id"].astype(str).isin(validation_race_ids).to_numpy()
    validation_mask = ~train_mask

    train_seq, train_ctx, train_y = X_seq23[train_mask], X_ctx23[train_mask], y23[train_mask]
    validation_seq = X_seq23[validation_mask]
    validation_ctx = X_ctx23[validation_mask]
    validation_y = y23[validation_mask]
    preprocessor = _preprocess_fit(
        train_seq,
        train_ctx,
        list(load_seq_windows("2023")[4].columns) if False else STEP_NAMES,
        CONTEXT_NAMES,
    )[0]

    lap_pre, train_seq_p, train_ctx_p = _preprocess_fit(
        train_seq,
        train_ctx,
        STEP_NAMES,
        CONTEXT_NAMES,
    )
    val_seq_p, val_ctx_p, val_seq_ind, val_ctx_ind = lap_pre.transform(
        validation_seq,
        validation_ctx,
    )
    val_seq_p = np.concatenate([val_seq_p, val_seq_ind], axis=-1)
    val_ctx_p = np.concatenate([val_ctx_p, val_ctx_ind], axis=-1)
    train_ridge_seq = train_seq_p.reshape(len(train_seq_p), -1)
    val_ridge_seq = val_seq_p.reshape(len(val_seq_p), -1)

    ridge_scores = []
    for alpha in (0.1, 1.0, 10.0, 100.0, 1000.0):
        model = LapRidge(alpha=alpha)
        ridge_train_seq = train_ridge_seq
        ridge_train_ctx = train_ctx_p
        model.fit(ridge_train_seq[:, :, None] if False else np.asarray(ridge_train_seq).reshape(len(ridge_train_seq), 5, -1),
                  np.asarray(ridge_train_ctx).reshape(len(ridge_train_ctx), -1),
                  train_y)
        prediction = model.predict(
            val_ridge_seq.reshape(len(val_ridge_seq), 5, -1),
            val_ctx_p,
        )
        ridge_scores.append((mae(validation_y, prediction), alpha))
    _, ridge_alpha = min(ridge_scores, key=lambda item: (item[0], item[1]))

    seq24_p, ctx24_p, seq24_ind, ctx24_ind = lap_pre.transform(X_seq24, X_ctx24)
    seq24_p = np.concatenate([seq24_p, seq24_ind], axis=-1)
    ctx24_p = np.concatenate([ctx24_p, ctx24_ind], axis=-1)

    lap_ridge = LapRidge(alpha=ridge_alpha)
    lap_ridge.fit(
        train_seq_p.reshape(len(train_seq_p), 5, -1),
        train_ctx_p,
        train_y,
    )
    lap_ridge_prediction = lap_ridge.predict(
        seq24_p,
        ctx24_p,
    )

    rnn_scores = []
    rnn_models = {}
    rnn_runtime_start = time.perf_counter()
    for hidden_units in (16, 32):
        for weight_decay in (1e-4, 1e-3):
            seed_predictions = []
            seed_maes = []
            seed_models = []
            for seed in range(5):
                model = VanillaRNN(
                    hidden_units=hidden_units,
                    weight_decay=weight_decay,
                    seed=seed,
                )
                model.fit(
                    train_seq,
                    train_ctx,
                    train_y,
                    validation_seq,
                    validation_ctx,
                    validation_y,
                    preprocessor=lap_pre,
                )
                prediction = model.predict(validation_seq, validation_ctx)
                seed_predictions.append(prediction)
                seed_maes.append(mae(validation_y, prediction))
                seed_models.append(model)
            average = np.mean(np.vstack(seed_predictions), axis=0)
            score = mae(validation_y, average)
            rnn_scores.append({
                "setup": "2023_validation_last5",
                "hidden_units": hidden_units,
                "weight_decay": weight_decay,
                "validation_mae": score,
                "per_seed_mae_mean": float(np.mean(seed_maes)),
                "per_seed_mae_std": float(np.std(seed_maes, ddof=0)),
            })
            rnn_models[(hidden_units, weight_decay)] = seed_models
    rnn_runtime = time.perf_counter() - rnn_runtime_start
    chosen = min(
        rnn_scores,
        key=lambda row: (row["validation_mae"], row["hidden_units"], row["weight_decay"]),
    )

    seed_models = rnn_models[(chosen["hidden_units"], chosen["weight_decay"])]
    rnn_predictions = np.mean(
        np.vstack([model.predict(X_seq24, X_ctx24) for model in seed_models]),
        axis=0,
    )

    l0 = L0Persistence().fit(X_seq24, X_ctx24, y24, index24)
    l0_prediction = l0.predict(X_seq24, X_ctx24)
    l1 = L1GroupMedian().fit(X_seq24, X_ctx24, y24, index24)
    l1_prediction = l1.predict(
        X_seq24,
        X_ctx24,
        jump_position=index24["jump_position"].fillna(0).to_numpy(dtype=int),
    )

    races24 = index24["race_id"].astype(str).to_numpy()
    predictions = {
        "L0": l0_prediction,
        "L1": l1_prediction,
        "lap_ridge": lap_ridge_prediction,
        "RNN": rnn_predictions,
    }
    lap_rows = []
    jump = index24["jump_position"].fillna(0).to_numpy(dtype=int)
    groups = {
        "overall": np.ones(len(jump), dtype=bool),
        "jump_0": jump == 0,
        "jump_1_4": (jump >= 1) & (jump <= 4),
        "jump_5": jump == 5,
    }
    for model_name, prediction in predictions.items():
        for group_name, mask in groups.items():
            low, high = race_bootstrap_ci(
                y24[mask],
                prediction[mask],
                races24[mask],
                n=2000,
                seed=0,
            )
            lap_rows.append({
                "model": model_name,
                "group": group_name,
                "n": int(mask.sum()),
                "mae": mae(y24[mask], prediction[mask]),
                "mae_ci_low": low,
                "mae_ci_high": high,
            })

    nan_rates = {
        **lap_pre.step_nan_rates,
        **lap_pre.context_nan_rates,
    }
    return (
        pd.DataFrame(lap_rows),
        pd.DataFrame(rnn_scores),
        chosen,
        predictions,
        seed_models,
        nan_rates,
        lap_pre,
        lap_ridge,
        ridge_alpha,
        rnn_runtime,
    )


def _metric_row(
    name,
    y,
    prediction,
    races,
    reference,
) -> dict:
    ci_low, ci_high = race_bootstrap_ci(
        y,
        prediction,
        races,
        n=2000,
        seed=0,
    )
    return {
        "model": name,
        "n": int(len(y)),
        "mae": mae(y, prediction),
        "mae_ci_low": ci_low,
        "mae_ci_high": ci_high,
        "rmse": rmse(y, prediction),
        "within_0_5s": within(y, prediction, 0.5),
    }


def _add_paired_rows(
    rows,
    y,
    races,
    predictions,
    lap_ridge_prediction,
):
    b1 = predictions["B1"]
    huber = predictions["Huber ridge"]
    for row in rows:
        name = row["model"]
        prediction = predictions[name]
        diff_b1 = paired_race_bootstrap_diff(
            y,
            prediction,
            b1,
            races,
            n=2000,
            seed=0,
        )
        diff_huber = paired_race_bootstrap_diff(
            y,
            prediction,
            huber,
            races,
            n=2000,
            seed=0,
        )
        diff_lap = paired_race_bootstrap_diff(
            y,
            prediction,
            lap_ridge_prediction,
            races,
            n=2000,
            seed=0,
        )
        row.update({
            "paired_vs_b1_mean": diff_b1[0],
            "paired_vs_b1_ci_low": diff_b1[1],
            "paired_vs_b1_ci_high": diff_b1[2],
            "paired_vs_b1_share_better": diff_b1[3],
            "paired_vs_huber_mean": diff_huber[0],
            "paired_vs_huber_ci_low": diff_huber[1],
            "paired_vs_huber_ci_high": diff_huber[2],
            "paired_vs_huber_share_better": diff_huber[3],
            "paired_vs_lap_ridge_mean": diff_lap[0],
            "paired_vs_lap_ridge_ci_low": diff_lap[1],
            "paired_vs_lap_ridge_ci_high": diff_lap[2],
            "paired_vs_lap_ridge_share_better": diff_lap[3],
        })
    return rows


def _rollout_results(lap_preprocessor, lap_ridge, l1, rnn_models):
    X_hist, X_ctx1, X_ctx2, _, _, _, index = load_rollout(
        "2024",
        common_only=True,
    )
    _, y_event, meta = load_event_features(
        "2024",
        common_only=True,
        exclude_mandated=False,
    )
    y_by_event = {
        str(event_id): float(target)
        for event_id, target in zip(
            meta["event_id"].astype(str),
            y_event.to_numpy(dtype=float),
        )
    }
    race_by_event = {
        str(event_id): str(race_id)
        for event_id, race_id in zip(
            meta["event_id"].astype(str),
            meta["race_id"].astype(str),
        )
    }
    event_ids = set(index["event_id"].astype(str))
    race_ids = np.array([
        race_by_event[event_id]
        for event_id in index["event_id"].astype(str)
    ])
    y_event = np.array([
        y_by_event[event_id]
        for event_id in index["event_id"].astype(str)
    ])

    order = {
        str(event_id): position
        for position, event_id in enumerate(index["event_id"].astype(str))
    }
    all_frame = pd.DataFrame({
        "event_id": index["event_id"].astype(str),
        "race_id": race_ids,
        "target": y_event,
    })

    rnn_average_predictions = []
    for model in rnn_models:
        rnn_average_predictions.append(model.predict(X_hist, X_ctx1))

    rollout_l1 = rollout(
        l1,
        lap_preprocessor,
        X_hist,
        X_ctx1,
        X_ctx2,
        {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
    )
    rollout_ridge = rollout(
        lap_ridge,
        lap_preprocessor,
        X_hist,
        X_ctx1,
        X_ctx2,
        {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
    )
    rollout_rnn = rollout(
        rnn_models[0],
        lap_preprocessor,
        X_hist,
        X_ctx1,
        X_ctx2,
        {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
    )
    if rnn_models:
        rnn_rollouts = [
            rollout(
                model,
                lap_preprocessor,
                X_hist,
                X_ctx1,
                X_ctx2,
                {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
            )
            for model in rnn_models
        ]
        rollout_rnn = np.mean(np.vstack(rnn_rollouts), axis=0)

    phase11 = pd.read_csv(RESULTS / "phase11_predictions_setupB.csv")
    phase11 = phase11.loc[
        phase11["event_id"].astype(str).isin(event_ids)
    ].copy()
    by_id = {str(row.event_id): row for row in phase11.itertuples(index=False)}
    predictions_by_id = {
        "B1": np.array([by_id[event_id].B1_median for event_id in all_frame["event_id"]]),
        "Huber ridge": np.array([by_id[event_id].huber_ridge for event_id in all_frame["event_id"]]),
        "MLP": np.array([by_id[event_id].mlp for event_id in all_frame["event_id"]]),
        "rollout_l1": rollout_l1,
        "rollout_lap_ridge": rollout_ridge,
        "rollout_rnn": rollout_rnn,
    }
    return all_frame, predictions_by_id, (rollout_l1, rollout_ridge, rollout_rnn)


def _rollout_table(all_frame, predictions, include_mandated):
    if include_mandated:
        frame = all_frame.copy()
    else:
        _, _, meta = load_event_features(
            "2024",
            common_only=True,
            exclude_mandated=True,
        )
        allowed = set(meta["event_id"].astype(str))
        frame = all_frame.loc[all_frame["event_id"].astype(str).isin(allowed)].copy()
    y = frame["target"].to_numpy(dtype=float)
    races = frame["race_id"].astype(str).to_numpy()
    positions = {event_id: index for index, event_id in enumerate(all_frame["event_id"].astype(str))}
    selected_positions = np.array([positions[event_id] for event_id in frame["event_id"].astype(str)])
    selected = {
        name: np.asarray(values)[selected_positions]
        for name, values in predictions.items()
    }
    rows = []
    for name in ("B1", "Huber ridge", "MLP", "rollout_l1", "rollout_lap_ridge", "rollout_rnn"):
        rows.append(_metric_row(name, y, selected[name], races, selected))
    lap_prediction = selected["rollout_lap_ridge"]
    rows = _add_paired_rows(rows, y, races, selected, lap_prediction)
    for row in rows:
        row["mandated_setting"] = "with_mandated" if include_mandated else "without_mandated"
    return pd.DataFrame(rows), selected


def main():
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    phase12_started = time.perf_counter()

    edge_score, edge_hidden, edge_decay = _mlp_edge()
    edge_result = (edge_score, edge_hidden, edge_decay)
    edge_changed = (edge_hidden, edge_decay) != (16, 0.01)

    lap_started = time.perf_counter()
    (
        lap_table,
        rnn_config_table,
        rnn_chosen,
        lap_predictions,
        rnn_models,
        nan_rates,
        lap_preprocessor,
        lap_ridge,
        ridge_alpha,
        rnn_runtime,
    ) = _lap_models()
    lap_runtime = time.perf_counter() - lap_started

    lap_table.to_csv(RESULTS / "phase12_lap_level.csv", index=False)
    rnn_config_table.to_csv(RESULTS / "phase12_config_search.csv", index=False)

    l1_model = L1GroupMedian()
    X_seq24, X_ctx24, y24, _, index24 = load_seq_windows("2024")
    X_seq23, X_ctx23, y23, _, index23 = load_seq_windows("2023")
    l1_model.fit(X_seq23, X_ctx23, y23, index23)

    rollout_started = time.perf_counter()
    all_frame, predictions, rollout_predictions = _rollout_results(
        lap_preprocessor,
        lap_ridge,
        l1_model,
        rnn_models,
    )
    rollout_full, selected_full = _rollout_table(all_frame, predictions, True)
    rollout_no, selected_no = _rollout_table(all_frame, predictions, False)
    rollout_table = pd.concat([rollout_full, rollout_no], ignore_index=True)
    rollout_table.to_csv(RESULTS / "phase12_rollout_setupB.csv", index=False)
    rollout_runtime = time.perf_counter() - rollout_started

    phase11 = pd.read_csv(RESULTS / "phase11_predictions_setupB.csv")
    allowed_ids = set(all_frame["event_id"].astype(str))
    phase12_predictions = phase11.loc[
        phase11["event_id"].astype(str).isin(allowed_ids)
    ].copy()
    roll_by_id = {
        str(event_id): (
            predictions["rollout_l1"][index],
            predictions["rollout_lap_ridge"][index],
            predictions["rollout_rnn"][index],
        )
        for index, event_id in enumerate(all_frame["event_id"].astype(str))
    }
    phase12_predictions["rollout_l1"] = phase12_predictions["event_id"].astype(str).map(
        lambda event_id: roll_by_id[event_id][0]
    )
    phase12_predictions["rollout_lap_ridge"] = phase12_predictions["event_id"].astype(str).map(
        lambda event_id: roll_by_id[event_id][1]
    )
    phase12_predictions["rollout_rnn"] = phase12_predictions["event_id"].astype(str).map(
        lambda event_id: roll_by_id[event_id][2]
    )
    phase12_predictions.to_csv(RESULTS / "phase12_predictions_setupB.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    for seed, model in enumerate(rnn_models):
        ax.plot(model.history.train_loss, alpha=0.7, label=f"Seed {seed} train")
        ax.plot(model.history.validation_mae, linestyle="--", alpha=0.7, label=f"Seed {seed} validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Huber loss / validation MAE")
    ax.set_title("Chosen Setup B RNN training curves")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "phase12_rnn_training_curves.png", dpi=150)
    plt.close(fig)

    lap_overall = lap_table.loc[
        lap_table["model"].eq("RNN") & lap_table["group"].eq("overall")
    ].iloc[0]
    lap_p5 = lap_table.loc[
        lap_table["model"].eq("RNN") & lap_table["group"].eq("jump_5")
    ].iloc[0]

    lines = [
        "# Phase 12: Lap-Level Models, Vanilla RNN and Rollout",
        "",
        "## Part 0 — MLP edge",
        "",
        f"- Extended choice: H={edge_hidden}, weight decay={edge_decay:g}, validation MAE={edge_score:.4f} s.",
        f"- Compared with the Phase 11 edge choice H=16, weight decay=0.01.",
        f"- The chosen configuration {'changed' if edge_changed else 'did not change'}.",
        "",
        "## Sequence preprocessing",
        "",
        "| Feature | Training NaN rate |",
        "|---|---:|",
    ]
    for name, rate in nan_rates.items():
        lines.append(f"| {name} | {rate:.4%} |")
    lines.extend([
        "",
        "## Lap-level table",
        "",
        "| Model | Group | n | MAE [95% CI] (s) |",
        "|---|---|---:|---|",
    ])
    for row in lap_table.to_dict(orient="records"):
        lines.append(
            f"| {row['model']} | {row['group']} | {row['n']} | "
            f"{row['mae']:.4f} [{row['mae_ci_low']:.4f}, {row['mae_ci_high']:.4f}] |"
        )
    lines.extend([
        "",
        "## Rollout table",
        "",
        "| Setting | Model | n | MAE [95% CI] (s) | RMSE (s) | Within 0.5 s | vs B1 | vs Huber | vs lap ridge |",
        "|---|---|---:|---|---:|---:|---|---|---|",
    ])
    for row in rollout_table.to_dict(orient="records"):
        lines.append(
            f"| {row['mandated_setting']} | {row['model']} | {row['n']} | "
            f"{row['mae']:.4f} [{row['mae_ci_low']:.4f}, {row['mae_ci_high']:.4f}] | "
            f"{row['rmse']:.4f} | {row['within_0_5s']:.3f} | "
            f"{row['paired_vs_b1_mean']:.4f} [{row['paired_vs_b1_ci_low']:.4f}, {row['paired_vs_b1_ci_high']:.4f}] | "
            f"{row['paired_vs_huber_mean']:.4f} [{row['paired_vs_huber_ci_low']:.4f}, {row['paired_vs_huber_ci_high']:.4f}] | "
            f"{row['paired_vs_lap_ridge_mean']:.4f} [{row['paired_vs_lap_ridge_ci_low']:.4f}, {row['paired_vs_lap_ridge_ci_high']:.4f}] |"
        )
    lines.extend([
        "",
        "## Plain rollout approximations",
        "",
        "- Lap 1 equals the last history lap plus Δ₁.",
        "- Lap 2 equals predicted lap 1 plus Δ₂.",
        "- The event prediction is their mean minus the mean of the last three history laps.",
        "- Sector splitting for synthetic lap 1 preserves the last history lap's sector proportions.",
        "",
        "## Plain conclusion",
        "",
        f"The RNN lap-level overall MAE is {lap_overall['mae']:.4f} s; position-5 MAE is {lap_p5['mae']:.4f} s.",
        "Lap-level training and recurrence are compared directly by lap ridge, RNN and event-level ridge in the rollout table.",
        "No Setup A sequence experiment was run because 22 nested folds × the RNN grid × five seeds would be too slow.",
        "",
        "## Runtimes",
        "",
        f"- MLP edge grid: included in total.",
        f"- Lap-level models: {lap_runtime:.2f} s.",
        f"- RNN training alone: {rnn_runtime:.2f} s.",
        f"- Rollout evaluation: {rollout_runtime:.2f} s.",
        f"- Total Phase 12: {time.perf_counter() - phase12_started:.2f} s.",
        "",
    ])
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Phase12 lap runtime: {lap_runtime:.2f} s")
    print(f"Phase12 RNN runtime: {rnn_runtime:.2f} s")
    print(f"Phase12 rollout runtime: {rollout_runtime:.2f} s")


if __name__ == "__main__":
    main()
