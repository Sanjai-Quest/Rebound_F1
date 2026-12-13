"""Run Phase 11 MLP experiments."""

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

from experiments import run_phase10
from src.data.loaders import load_event_features
from src.models.metrics import mae, paired_race_bootstrap_diff, race_bootstrap_ci, rmse, within
from src.models.mlp import MLP
from src.models.train_utils import validation_races


RESULTS = ROOT / "results"
REPORT = ROOT / "reports" / "phase11_mlp.md"
FIGURES = ROOT / "reports" / "figures"
CONFIGS = [
    (hidden_units, weight_decay)
    for hidden_units in (16, 32)
    for weight_decay in (1e-4, 1e-3, 1e-2)
]
SETUP_A_CONFIGS = CONFIGS
BOOTSTRAP_REPLICATES = 2000


def _frame(season: str, include_mandated: bool) -> pd.DataFrame:
    X, y, meta = load_event_features(
        season,
        common_only=True,
        exclude_mandated=not include_mandated,
    )
    frame = X.copy()
    for column in meta.columns:
        frame[column] = meta[column].to_numpy()
    frame["target_pace_delta"] = y.to_numpy()
    return frame.reset_index(drop=True)


def _race_subset(frame: pd.DataFrame, race_ids) -> pd.DataFrame:
    allowed = {str(race) for race in race_ids}
    return frame.loc[
        frame["race_id"].astype(str).isin(allowed)
    ].copy().reset_index(drop=True)


def _train_seed_average(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    feature_columns: list[str],
    hidden_units: int,
    weight_decay: float,
) -> tuple[float, list[float], list[MLP]]:
    models = []
    predictions = []
    for seed in range(5):
        model = MLP(
            hidden_units=hidden_units,
            weight_decay=weight_decay,
            seed=seed,
        )
        model.fit(
            train_frame[feature_columns],
            train_frame["target_pace_delta"].to_numpy(dtype=float),
            validation_frame[feature_columns],
            validation_frame["target_pace_delta"].to_numpy(dtype=float),
        )
        models.append(model)
        predictions.append(model.predict(validation_frame[feature_columns]))
    average = np.mean(np.vstack(predictions), axis=0)
    mae_value = mae(
        validation_frame["target_pace_delta"].to_numpy(dtype=float),
        average,
    )
    seed_maes = [
        mae(
            validation_frame["target_pace_delta"].to_numpy(dtype=float),
            prediction,
        )
        for prediction in predictions
    ]
    return mae_value, seed_maes, models


def _predict_seed_average(
    train_frame: pd.DataFrame,
    validation_frame: pd.DataFrame,
    evaluate_frame: pd.DataFrame,
    feature_columns: list[str],
    hidden_units: int,
    weight_decay: float,
) -> tuple[np.ndarray, list[float], list[MLP]]:
    models = []
    predictions = []
    seed_maes = []
    y = evaluate_frame["target_pace_delta"].to_numpy(dtype=float)
    for seed in range(5):
        model = MLP(
            hidden_units=hidden_units,
            weight_decay=weight_decay,
            seed=seed,
        )
        model.fit(
            train_frame[feature_columns],
            train_frame["target_pace_delta"].to_numpy(dtype=float),
            validation_frame[feature_columns],
            validation_frame["target_pace_delta"].to_numpy(dtype=float),
        )
        prediction = model.predict(evaluate_frame[feature_columns])
        models.append(model)
        predictions.append(prediction)
        seed_maes.append(mae(y, prediction))
    return np.mean(np.vstack(predictions), axis=0), seed_maes, models


def _metric_row(
    model_name: str,
    y: np.ndarray,
    prediction: np.ndarray,
    races: np.ndarray,
    include_mandated: bool,
    reference_b1: np.ndarray,
    reference_huber: np.ndarray,
    per_seed_maes: list[float] | None = None,
) -> dict:
    ci_low, ci_high = race_bootstrap_ci(
        y,
        prediction,
        races,
        n=BOOTSTRAP_REPLICATES,
        seed=0,
    )
    diff_b1 = paired_race_bootstrap_diff(
        y,
        prediction,
        reference_b1,
        races,
        n=BOOTSTRAP_REPLICATES,
        seed=0,
    )
    diff_huber = paired_race_bootstrap_diff(
        y,
        prediction,
        reference_huber,
        races,
        n=BOOTSTRAP_REPLICATES,
        seed=0,
    )
    row = {
        "model": model_name,
        "mandated_setting": "with_mandated" if include_mandated else "without_mandated",
        "n": int(len(y)),
        "mae": mae(y, prediction),
        "mae_ci_low": ci_low,
        "mae_ci_high": ci_high,
        "rmse": rmse(y, prediction),
        "within_0_5s": within(y, prediction, 0.5),
        "paired_vs_b1_mean": diff_b1[0],
        "paired_vs_b1_ci_low": diff_b1[1],
        "paired_vs_b1_ci_high": diff_b1[2],
        "paired_vs_b1_share_better": diff_b1[3],
        "paired_vs_huber_mean": diff_huber[0],
        "paired_vs_huber_ci_low": diff_huber[1],
        "paired_vs_huber_ci_high": diff_huber[2],
        "paired_vs_huber_share_better": diff_huber[3],
    }
    if per_seed_maes:
        row["per_seed_mae_mean"] = float(np.mean(per_seed_maes))
        row["per_seed_mae_std"] = float(np.std(per_seed_maes, ddof=0))
    else:
        row["per_seed_mae_mean"] = np.nan
        row["per_seed_mae_std"] = np.nan
    return row


def _setup_b(include_mandated: bool, feature_columns: list[str], config_search: list[dict]):
    result, ridge_predictions, alpha_plain, alpha_huber, ridge_model, evaluate, _ = (
        run_phase10._select_and_run_setup_b(
            include_mandated,
            feature_columns,
        )
    )
    train = run_phase10._race_subset(
        run_phase10._frame("2023", include_mandated),
        run_phase10.get_split("exp1_dev")["train"]["2023"],
    )
    train_races = set(train["race_id"].astype(str))
    validation_race_ids = validation_races(train_races, "2023", k=5)
    validation = _race_subset(train, validation_race_ids)
    fit_train = _race_subset(
        train,
        [race for race in train_races if race not in set(validation_race_ids)],
    )

    config_scores = []
    chosen_models = []
    for hidden_units, weight_decay in CONFIGS:
        validation_mae, seed_maes, models = _train_seed_average(
            fit_train,
            validation,
            feature_columns,
            hidden_units,
            weight_decay,
        )
        config_scores.append((validation_mae, hidden_units, weight_decay, seed_maes))
        config_search.append({
            "setup": "B",
            "fold": "2023_validation_last5",
            "hidden_units": hidden_units,
            "weight_decay": weight_decay,
            "validation_mae": validation_mae,
            "per_seed_mae_mean": float(np.mean(seed_maes)),
            "per_seed_mae_std": float(np.std(seed_maes, ddof=0)),
        })
    _, hidden_units, weight_decay, _ = min(
        config_scores,
        key=lambda item: (item[0], item[1], item[2]),
    )
    mlp_prediction, mlp_seed_maes, chosen_models = _predict_seed_average(
        fit_train,
        validation,
        evaluate,
        feature_columns,
        hidden_units,
        weight_decay,
    )

    y = evaluate["target_pace_delta"].to_numpy(dtype=float)
    races = evaluate["race_id"].astype(str).to_numpy()
    rows = [
        _metric_row("B1", y, ridge_predictions["B1_median"], races, include_mandated,
                    ridge_predictions["B1_median"], ridge_predictions["huber_ridge"]),
        _metric_row("ridge", y, ridge_predictions["ridge"], races, include_mandated,
                    ridge_predictions["B1_median"], ridge_predictions["huber_ridge"]),
        _metric_row("Huber ridge", y, ridge_predictions["huber_ridge"], races, include_mandated,
                    ridge_predictions["B1_median"], ridge_predictions["huber_ridge"]),
        _metric_row("MLP", y, mlp_prediction, races, include_mandated,
                    ridge_predictions["B1_median"], ridge_predictions["huber_ridge"],
                    mlp_seed_maes),
    ]
    return (
        pd.DataFrame(rows),
        evaluate,
        mlp_prediction,
        (hidden_units, weight_decay),
        chosen_models,
        (alpha_plain, alpha_huber),
    )


def _setup_a(include_mandated: bool, feature_columns: list[str], config_search: list[dict]):
    ridge_predictions, alpha_history, _, _ = run_phase10._run_setup_a(
        include_mandated,
        feature_columns,
    )
    frame = run_phase10._frame("2023", include_mandated)
    y = frame["target_pace_delta"].to_numpy(dtype=float)
    races = frame["race_id"].astype(str).to_numpy()
    mlp_predictions = np.full(len(frame), np.nan, dtype=float)
    mlp_seed_predictions = [
        np.full(len(frame), np.nan, dtype=float)
        for _ in range(5)
    ]
    positions = {
        str(event_id): index
        for index, event_id in enumerate(frame["event_id"].astype(str))
    }

    for fold in run_phase10._outer_folds():
        held_out = str(fold["evaluate"]["2023"][0])
        outer_train_races = set(map(str, fold["train"]["2023"])) & set(
            frame["race_id"].astype(str)
        )
        outer_train = _race_subset(frame, outer_train_races)
        held_out_frame = _race_subset(frame, [held_out])
        validation_race_ids = validation_races(outer_train_races, "2023", k=5)
        validation = _race_subset(outer_train, validation_race_ids)
        fit_train = _race_subset(
            outer_train,
            [race for race in outer_train_races if race not in set(validation_race_ids)],
        )
        scores = []
        for hidden_units, weight_decay in SETUP_A_CONFIGS:
            validation_mae, seed_maes, _ = _train_seed_average(
                fit_train,
                validation,
                feature_columns,
                hidden_units,
                weight_decay,
            )
            scores.append((validation_mae, hidden_units, weight_decay, seed_maes))
            config_search.append({
                "setup": "A",
                "fold": held_out,
                "hidden_units": hidden_units,
                "weight_decay": weight_decay,
                "validation_mae": validation_mae,
                "per_seed_mae_mean": float(np.mean(seed_maes)),
                "per_seed_mae_std": float(np.std(seed_maes, ddof=0)),
            })
        _, hidden_units, weight_decay, _ = min(
            scores,
            key=lambda item: (item[0], item[1], item[2]),
        )
        prediction, seed_maes, seed_models = _predict_seed_average(
            fit_train,
            validation,
            held_out_frame,
            feature_columns,
            hidden_units,
            weight_decay,
        )
        for event_id, value in zip(
            held_out_frame["event_id"].astype(str),
            prediction,
        ):
            mlp_predictions[positions[event_id]] = value
        for seed, seed_model in enumerate(seed_models):
            seed_prediction = seed_model.predict(held_out_frame[feature_columns])
            for event_id, value in zip(
                held_out_frame["event_id"].astype(str),
                seed_prediction,
            ):
                mlp_seed_predictions[seed][positions[event_id]] = value

    if not np.isfinite(mlp_predictions).all():
        raise RuntimeError("Setup A MLP predictions are incomplete")
    per_seed_maes = [
        mae(y, mlp_seed_predictions[seed])
        for seed in range(5)
    ]

    rows = [
        _metric_row("B1", y, ridge_predictions["B1_median"], races, include_mandated,
                    ridge_predictions["B1_median"], ridge_predictions["huber_ridge"]),
        _metric_row("ridge", y, ridge_predictions["ridge"], races, include_mandated,
                    ridge_predictions["B1_median"], ridge_predictions["huber_ridge"]),
        _metric_row("Huber ridge", y, ridge_predictions["huber_ridge"], races, include_mandated,
                    ridge_predictions["B1_median"], ridge_predictions["huber_ridge"]),
        _metric_row("MLP", y, mlp_predictions, races, include_mandated,
                    ridge_predictions["B1_median"], ridge_predictions["huber_ridge"],
                    per_seed_maes),
    ]
    return pd.DataFrame(rows), per_seed_maes


def _table(frame: pd.DataFrame) -> str:
    lines = [
        "| Model | n | MAE [95% CI] (s) | RMSE (s) | Within 0.5 s | per-seed MAE mean ± std (s) | paired vs B1: diff [CI], share better | paired vs Huber: diff [CI], share better |",
        "|---|---:|---|---:|---:|---|---|---|",
    ]
    for row in frame.to_dict(orient="records"):
        seed = (
            f"{row['per_seed_mae_mean']:.4f} ± {row['per_seed_mae_std']:.4f}"
            if pd.notna(row["per_seed_mae_mean"])
            else "n/a"
        )
        lines.append(
            f"| {row['model']} | {row['n']} | "
            f"{row['mae']:.4f} [{row['mae_ci_low']:.4f}, {row['mae_ci_high']:.4f}] | "
            f"{row['rmse']:.4f} | {row['within_0_5s']:.3f} | {seed} | "
            f"{row['paired_vs_b1_mean']:.4f} "
            "[{:.4f}, {:.4f}], {:.3f} | ".format(
                row["paired_vs_b1_ci_low"],
                row["paired_vs_b1_ci_high"],
                row["paired_vs_b1_share_better"],
            )
            + f"{row['paired_vs_huber_mean']:.4f} "
            "[{:.4f}, {:.4f}], {:.3f} |".format(
                row["paired_vs_huber_ci_low"],
                row["paired_vs_huber_ci_high"],
                row["paired_vs_huber_share_better"],
            )
        )
    return "\n".join(lines)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    X_2023, _, _ = load_event_features("2023", common_only=True)
    feature_columns = list(X_2023.columns)
    config_search = []

    setup_started = time.perf_counter()
    setup_b_full, evaluate_b, mlp_b, chosen_b, chosen_b_models, ridge_alphas = (
        _setup_b(True, feature_columns, config_search)
    )
    setup_b_no, evaluate_b_no, mlp_b_no, chosen_b_no, chosen_b_models_no, ridge_alphas_no = (
        _setup_b(False, feature_columns, config_search)
    )
    setup_b_runtime = time.perf_counter() - setup_started

    setup_a_started = time.perf_counter()
    setup_a_full, seed_maes_a_full = _setup_a(True, feature_columns, config_search)
    setup_a_no, seed_maes_a_no = _setup_a(False, feature_columns, config_search)
    setup_a_runtime = time.perf_counter() - setup_a_started

    setup_b_table = pd.concat([setup_b_full, setup_b_no], ignore_index=True)
    setup_a_table = pd.concat([setup_a_full, setup_a_no], ignore_index=True)
    setup_b_table.to_csv(RESULTS / "phase11_setupB.csv", index=False)
    setup_a_table.to_csv(RESULTS / "phase11_setupA.csv", index=False)
    pd.DataFrame(config_search).to_csv(RESULTS / "phase11_config_search.csv", index=False)

    phase10_predictions = pd.read_csv(RESULTS / "phase10_predictions_setupB.csv")
    evaluate_ids = evaluate_b["event_id"].astype(str)
    mlp_by_id = pd.DataFrame({
        "event_id": evaluate_ids,
        "mlp": mlp_b,
    })
    if set(phase10_predictions["event_id"].astype(str)) != set(evaluate_ids):
        raise RuntimeError("Phase 10 prediction keys do not match Setup B common events")
    phase11_predictions = phase10_predictions.merge(
        mlp_by_id,
        on="event_id",
        how="left",
        validate="one_to_one",
    )
    if len(phase11_predictions) != len(phase10_predictions):
        raise RuntimeError("Phase 11 prediction merge changed row count")
    phase11_predictions.to_csv(RESULTS / "phase11_predictions_setupB.csv", index=False)

    fig, ax = plt.subplots(figsize=(8, 5))
    for seed, model in enumerate(chosen_b_models):
        ax.plot(model.history.train_loss, alpha=0.7, label=f"Seed {seed} train")
        ax.plot(model.history.validation_mae, linestyle="--", alpha=0.7, label=f"Seed {seed} validation")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Huber loss / validation MAE")
    ax.set_title("Chosen Setup B MLP training curves")
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "phase11_training_curves.png", dpi=150)
    plt.close(fig)

    full_b_mlp = setup_b_full.loc[setup_b_full["model"].eq("MLP")].iloc[0]
    no_b_mlp = setup_b_no.loc[setup_b_no["model"].eq("MLP")].iloc[0]
    full_a_mlp = setup_a_full.loc[setup_a_full["model"].eq("MLP")].iloc[0]
    no_a_mlp = setup_a_no.loc[setup_a_no["model"].eq("MLP")].iloc[0]
    conclusion = (
        "The MLP beats Huber ridge only if its paired difference is entirely below zero. "
        f"Setup B result: {full_b_mlp['paired_vs_huber_mean']:.4f} "
        f"[{full_b_mlp['paired_vs_huber_ci_low']:.4f}, "
        f"{full_b_mlp['paired_vs_huber_ci_high']:.4f}] s."
    )

    lines = [
        "# Phase 11: Training Utilities, Gradient Checks, MLP",
        "",
        "## Part 0 findings",
        "",
        "- Old no-Qatar 2024 count: **439**.",
        "- Fixed no-Qatar 2024 count: **441**.",
        "- Removed event_ids from the old name-based filter: "
        "`2024_qatar_grand_prix_BOT_pit_24_25`, "
        "`2024_qatar_grand_prix_RUS_pit_23_24`.",
        "- Cause: `experiments/run_phase10.py` filtered `_frame()` by `_qatar_grand_prix` after the manifest had already used `race_flags.json`. It was removed; no-Qatar is now race-flag based.",
        "- The 2024 Qatar races have `mandated_stint_limit_laps = null`, so both events remain in the no-mandated set.",
        "",
        "## Chosen Setup B configuration",
        "",
        f"- Hidden units: **{chosen_b[0]}**",
        f"- Weight decay: **{chosen_b[1]:g}**",
        "- Selected by the lowest 5-seed average validation MAE on the last 5 2023 races.",
        "",
        "## Setup B",
        "",
        "### With mandated-limit races",
        "",
        _table(setup_b_full),
        "",
        "### Without mandated-limit races",
        "",
        _table(setup_b_no),
        "",
        "## Setup A",
        "",
        "### With mandated-limit races",
        "",
        _table(setup_a_full),
        "",
        "### Without mandated-limit races",
        "",
        _table(setup_a_no),
        "",
        "## Training curves",
        "",
        "![Phase 11 training curves](figures/phase11_training_curves.png)",
        "",
        "## Plain conclusion",
        "",
        conclusion,
        "",
        "## Runtime",
        "",
        f"- Setup B: {setup_b_runtime:.2f} s.",
        f"- Setup A: {setup_a_runtime:.2f} s.",
        "- Setup A used the full six-config grid.",
        "",
    ]
    REPORT.write_text("\n".join(lines), encoding="utf-8")
    print(f"Phase11 Setup B runtime: {setup_b_runtime:.2f} s")
    print(f"Phase11 Setup A runtime: {setup_a_runtime:.2f} s")


if __name__ == "__main__":
    main()
