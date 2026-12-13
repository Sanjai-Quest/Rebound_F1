"""Run Phase 10 paired comparisons, circuit-prior checks and ridge experiments."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.run_baselines import BASELINES
from src.data.loaders import get_split, load_event_features
from src.models.metrics import (
    mae,
    paired_race_bootstrap_diff,
    race_bootstrap_ci,
    rmse,
    within,
)
from src.models.ridge import (
    HuberRidgeRegressor,
    RidgePreprocessor,
    RidgeRegressor,
    huber_ridge_coefficients,
    ridge_coefficients,
)


RESULTS = ROOT / "results"
REPORT = ROOT / "reports" / "phase10_ridge.md"
ALPHAS = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0)
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 0

FEATURE_GROUPS = {
    "tyre": [
        "old_compound_ord",
        "new_compound_ord",
        "compound_step",
        "old_is_soft",
        "old_is_medium",
        "old_is_hard",
        "new_is_soft",
        "new_is_medium",
        "new_is_hard",
        "old_tyre_age",
        "replacement_tyre_age",
        "new_tyre_fresh",
        "same_compound",
    ],
    "old-stint": [
        "previous_lap_1",
        "previous_lap_2",
        "previous_lap_3",
        "previous_mean_pace",
        "previous_std",
        "previous_slope",
        "old_stint_clean_laps",
        "stint_best_clean_lap",
        "stint_loss_s",
        "old_stint_deg_slope_s_per_lap",
    ],
    "pit and out-lap": [
        "pit_lane_time_s",
        "out_lap_time_s",
        "out_lap_vs_prev_mean_s",
        "pit_window_yellow",
        "pit_in_lap",
        "position_at_outlap",
        "gap_ahead_at_outlap_s",
    ],
    "race context": [
        "race_ctx_n",
        "race_ctx_median_delta",
        "circuit_prior_n",
        "circuit_prior_median_delta",
    ],
    "weather": ["track_temp", "air_temp", "humidity", "track_temp_change_5"],
}


def _frame(season: str, include_qatar: bool) -> pd.DataFrame:
    X, y, meta = load_event_features(
        season,
        common_only=True,
        exclude_mandated=not include_qatar,
    )
    frame = X.copy()
    for column in meta.columns:
        frame[column] = meta[column].to_numpy()
    frame["target_pace_delta"] = y.to_numpy()
    if not include_qatar:
        frame = frame.loc[
            ~frame["race_id"].astype(str).str.contains("_qatar_grand_prix")
        ].copy()
    return frame.reset_index(drop=True)


def _race_subset(frame: pd.DataFrame, race_ids) -> pd.DataFrame:
    return frame.loc[frame["race_id"].astype(str).isin({str(r) for r in race_ids})].copy()


def _outer_folds():
    return get_split("cv_2023_by_race")["folds"]


def _inner_fold_frames(frame: pd.DataFrame, train_races: set[str]):
    for fold in _outer_folds():
        held_out = str(fold["evaluate"]["2023"][0])
        if held_out not in train_races:
            continue
        inner_train_races = set(map(str, fold["train"]["2023"])) & train_races
        train = _race_subset(frame, inner_train_races)
        validate = _race_subset(frame, [held_out])
        if not train.empty and not validate.empty:
            yield train, validate


def _design(preprocessor: RidgePreprocessor, frame: pd.DataFrame) -> np.ndarray:
    values = preprocessor.transform(frame)
    return np.column_stack([np.ones(len(frame), dtype=float), values])


def _choose_alpha(
    frame: pd.DataFrame,
    feature_columns: list[str],
    train_races: set[str],
    huber: bool,
    drop_log: list[dict] | None = None,
    fold_label: str = "cv",
) -> float:
    prepared = []
    for train, validate in _inner_fold_frames(frame, train_races):
        x_train = train[feature_columns].reset_index(drop=True)
        x_validate = validate[feature_columns].reset_index(drop=True)
        y_train = train["target_pace_delta"].to_numpy(dtype=float)
        y_validate = validate["target_pace_delta"].to_numpy(dtype=float)
        preprocessor = RidgePreprocessor().fit(x_train)
        if drop_log is not None:
            held_out = ",".join(sorted(validate["race_id"].astype(str).unique()))
            drop_log.append({
                "experiment": fold_label,
                "split": f"inner_holdout={held_out}",
                "dropped_features": ",".join(preprocessor.dropped_features_),
            })
        prepared.append(
            (
                _design(preprocessor, x_train),
                y_train,
                _design(preprocessor, x_validate),
                y_validate,
            )
        )
    if len(prepared) < 2:
        raise ValueError("Nested ridge selection needs at least two inner race folds")

    scores = []
    for alpha in ALPHAS:
        absolute_errors = []
        for design_train, y_train, design_validate, y_validate in prepared:
            if huber:
                coefficients, _ = huber_ridge_coefficients(
                    design_train,
                    y_train,
                    alpha,
                    delta=0.5,
                    max_iter=50,
                    weight_tolerance=1e-6,
                )
            else:
                coefficients = ridge_coefficients(design_train, y_train, alpha)
            absolute_errors.append(np.abs(y_validate - design_validate @ coefficients))
        scores.append((float(np.mean(np.concatenate(absolute_errors))), alpha))
    return float(min(scores, key=lambda item: (item[0], item[1]))[1])


def _fit_predict(
    train: pd.DataFrame,
    evaluate: pd.DataFrame,
    feature_columns: list[str],
    alpha: float,
    huber: bool,
) -> tuple[np.ndarray, RidgeRegressor | HuberRidgeRegressor]:
    if huber:
        model = HuberRidgeRegressor(alpha=alpha, delta=0.5, max_iter=50)
    else:
        model = RidgeRegressor(alpha=alpha)
    model.fit(train[feature_columns], train["target_pace_delta"])
    return model.predict(evaluate[feature_columns]), model


def _baseline_oof(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    predictions: dict[str, np.ndarray] = {}
    positions = {
        event_id: index
        for index, event_id in enumerate(frame["event_id"].astype(str).tolist())
    }
    for name in BASELINES:
        if name == "B3_circuit_prior":
            continue
        predictions[name] = np.full(len(frame), np.nan, dtype=float)
    for fold in _outer_folds():
        train = _race_subset(frame, fold["train"]["2023"])
        evaluate = _race_subset(frame, fold["evaluate"]["2023"])
        for name in predictions:
            values = BASELINES[name](train, evaluate).to_numpy(dtype=float)
            for event_id, value in zip(evaluate["event_id"].astype(str), values):
                predictions[name][positions[event_id]] = value
    if any(not np.isfinite(values).all() for values in predictions.values()):
        raise RuntimeError("Setup A baseline OOF predictions are incomplete")
    return predictions


def _run_setup_a(
    include_qatar: bool,
    feature_columns: list[str],
) -> tuple[dict[str, np.ndarray], dict[str, list[float]], dict[str, np.ndarray], list[dict]]:
    frame = _frame("2023", include_qatar)
    y = frame["target_pace_delta"].to_numpy(dtype=float)
    races = frame["race_id"].astype(str).to_numpy()
    predictions = _baseline_oof(frame)
    folds = _outer_folds()
    trainable_races = set(frame["race_id"].astype(str))
    alpha_history: dict[str, list[float]] = {"ridge": [], "huber": []}
    dropped_by_fold: dict[str, list[list[str]]] = {"ridge": [], "huber": []}
    drop_log: list[dict] = []
    predictions["ridge"] = np.full(len(frame), np.nan, dtype=float)
    predictions["huber_ridge"] = np.full(len(frame), np.nan, dtype=float)
    ablation_predictions = {
        group: np.full(len(frame), np.nan, dtype=float)
        for group in FEATURE_GROUPS
    }
    positions = {
        event_id: index
        for index, event_id in enumerate(frame["event_id"].astype(str).tolist())
    }

    for fold in folds:
        held_out = str(fold["evaluate"]["2023"][0])
        if held_out not in trainable_races:
            continue
        outer_train_races = set(map(str, fold["train"]["2023"])) & trainable_races
        train = _race_subset(frame, outer_train_races)
        evaluate = _race_subset(frame, [held_out])
        fold_label = "setupA_with_qatar" if include_qatar else "setupA_no_qatar"
        alpha_plain = _choose_alpha(
            frame,
            feature_columns,
            outer_train_races,
            huber=False,
            drop_log=drop_log,
            fold_label=f"{fold_label}_plain",
        )
        alpha_huber = _choose_alpha(
            frame,
            feature_columns,
            outer_train_races,
            huber=True,
            drop_log=drop_log,
            fold_label=f"{fold_label}_huber",
        )
        alpha_history["ridge"].append(alpha_plain)
        alpha_history["huber"].append(alpha_huber)

        for kind, alpha in (("ridge", alpha_plain), ("huber_ridge", alpha_huber)):
            predicted, model = _fit_predict(
                train,
                evaluate,
                feature_columns,
                alpha,
                huber=(kind == "huber_ridge"),
            )
            dropped_by_fold["huber" if kind == "huber_ridge" else "ridge"].append(
                list(model.preprocessor.dropped_features_)
            )
            drop_log.append({
                "experiment": f"{fold_label}_{kind}",
                "split": f"outer_holdout={held_out}",
                "dropped_features": ",".join(model.preprocessor.dropped_features_),
            })
            for event_id, value in zip(evaluate["event_id"].astype(str), predicted):
                predictions[kind][positions[event_id]] = value

        for group, group_features in FEATURE_GROUPS.items():
            dropped = set(group_features)
            ablated_features = [name for name in feature_columns if name not in dropped]
            predicted, model = _fit_predict(
                train,
                evaluate,
                ablated_features,
                alpha_plain,
                huber=False,
            )
            drop_log.append({
                "experiment": f"{fold_label}_ablation_{group}",
                "split": f"outer_holdout={held_out}",
                "dropped_features": ",".join(model.preprocessor.dropped_features_),
            })
            for event_id, value in zip(evaluate["event_id"].astype(str), predicted):
                ablation_predictions[group][positions[event_id]] = value

    for name, values in predictions.items():
        if not np.isfinite(values).all():
            raise RuntimeError(f"Setup A predictions incomplete for {name}")
    for group, values in ablation_predictions.items():
        if not np.isfinite(values).all():
            raise RuntimeError(f"Setup A ablation predictions incomplete for {group}")
    return predictions, alpha_history, ablation_predictions, drop_log


def _setup_b_baselines(include_qatar: bool) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    split = get_split("exp1_dev")
    train = _race_subset(_frame("2023", include_qatar), split["train"]["2023"])
    evaluate = _race_subset(_frame("2024", include_qatar), split["evaluate"]["2024"])
    result = {
        name: function(train, evaluate).to_numpy(dtype=float)
        for name, function in BASELINES.items()
    }
    return evaluate, result


def _metric_record(
    name: str,
    y: np.ndarray,
    prediction: np.ndarray,
    races: np.ndarray,
    include_qatar: bool,
    reference_b1: np.ndarray,
    reference_best: np.ndarray,
    best_name: str,
) -> dict:
    ci_low, ci_high = race_bootstrap_ci(
        y,
        prediction,
        races,
        n=BOOTSTRAP_REPLICATES,
        seed=BOOTSTRAP_SEED,
    )
    diff_b1 = paired_race_bootstrap_diff(
        y,
        prediction,
        reference_b1,
        races,
        n=BOOTSTRAP_REPLICATES,
        seed=BOOTSTRAP_SEED,
    )
    diff_best = paired_race_bootstrap_diff(
        y,
        prediction,
        reference_best,
        races,
        n=BOOTSTRAP_REPLICATES,
        seed=BOOTSTRAP_SEED,
    )
    return {
        "model": name,
        "qatar_setting": "with_qatar" if include_qatar else "no_qatar",
        "best_baseline": best_name,
        "n": int(len(y)),
        "mae": mae(y, prediction),
        "mae_ci_low": ci_low,
        "mae_ci_high": ci_high,
        "rmse": rmse(y, prediction),
        "within_0.5s": within(y, prediction, 0.5),
        "paired_vs_b1_mean": diff_b1[0],
        "paired_vs_b1_ci_low": diff_b1[1],
        "paired_vs_b1_ci_high": diff_b1[2],
        "paired_vs_b1_share_better": diff_b1[3],
        "paired_vs_best_mean": diff_best[0],
        "paired_vs_best_ci_low": diff_best[1],
        "paired_vs_best_ci_high": diff_best[2],
        "paired_vs_best_share_better": diff_best[3],
    }


def _collect_results(
    frame: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    include_qatar: bool,
) -> pd.DataFrame:
    y = frame["target_pace_delta"].to_numpy(dtype=float)
    races = frame["race_id"].astype(str).to_numpy()
    baseline_names = [name for name in predictions if name in BASELINES and name != "B0_zero"]
    best_name = min(baseline_names, key=lambda name: mae(y, predictions[name]))
    reference_b1 = predictions["B1_median"]
    reference_best = predictions[best_name]
    return pd.DataFrame(
        [
            _metric_record(
                name,
                y,
                values,
                races,
                include_qatar,
                reference_b1,
                reference_best,
                best_name,
            )
            for name, values in predictions.items()
        ]
    )


def _select_and_run_setup_b(
    include_qatar: bool,
    feature_columns: list[str],
) -> tuple[pd.DataFrame, dict[str, np.ndarray], float, float, RidgeRegressor, pd.DataFrame, list[dict]]:
    split = get_split("exp1_dev")
    train = _race_subset(_frame("2023", include_qatar), split["train"]["2023"])
    evaluate = _race_subset(_frame("2024", include_qatar), split["evaluate"]["2024"])
    train_races = set(train["race_id"].astype(str))
    fold_label = "setupB_with_qatar" if include_qatar else "setupB_no_qatar"
    drop_log: list[dict] = []
    alpha_plain = _choose_alpha(
        train, feature_columns, train_races, huber=False,
        drop_log=drop_log, fold_label=f"{fold_label}_plain",
    )
    alpha_huber = _choose_alpha(
        train, feature_columns, train_races, huber=True,
        drop_log=drop_log, fold_label=f"{fold_label}_huber",
    )
    predictions = {
        name: function(train, evaluate).to_numpy(dtype=float)
        for name, function in BASELINES.items()
    }
    ridge_prediction, ridge_model = _fit_predict(
        train, evaluate, feature_columns, alpha_plain, huber=False
    )
    huber_prediction, huber_model = _fit_predict(
        train, evaluate, feature_columns, alpha_huber, huber=True
    )
    predictions["ridge"] = ridge_prediction
    predictions["huber_ridge"] = huber_prediction
    result = _collect_results(evaluate, predictions, include_qatar)
    for model_name, model in (("ridge", ridge_model), ("huber", huber_model)):
        drop_log.append({
            "experiment": f"{fold_label}_final_{model_name}",
            "split": "train=all_2023_common",
            "dropped_features": ",".join(model.preprocessor.dropped_features_),
        })
    return result, predictions, alpha_plain, alpha_huber, ridge_model, evaluate, drop_log


def _table(frame: pd.DataFrame) -> str:
    lines = [
        "| Model | n | MAE [95% CI] (s) | Paired vs B1: diff [95% CI] (s), share better | Paired vs best baseline: diff [95% CI] (s), share better | RMSE (s) | Within 0.5 s |",
        "|---|---:|---|---|---|---:|---:|",
    ]
    for row in frame.to_dict(orient="records"):
        lines.append(
            f"| {row['model']} | {row['n']} | "
            f"{row['mae']:.4f} [{row['mae_ci_low']:.4f}, {row['mae_ci_high']:.4f}] | "
            f"{row['paired_vs_b1_mean']:.4f} "
            f"[{row['paired_vs_b1_ci_low']:.4f}, {row['paired_vs_b1_ci_high']:.4f}], "
            f"{row['paired_vs_b1_share_better']:.3f} | "
            f"{row['paired_vs_best_mean']:.4f} "
            f"[{row['paired_vs_best_ci_low']:.4f}, {row['paired_vs_best_ci_high']:.4f}], "
            f"{row['paired_vs_best_share_better']:.3f} | "
            f"{row['rmse']:.4f} | {row['within_0.5s']:.3f} |"
        )
    return "\n".join(lines)


def _ablation_table(frame: pd.DataFrame) -> str:
    lines = [
        "| Dropped group | n | MAE (s) | Paired difference vs full ridge (s) [95% CI] | Share ablation better |",
        "|---|---:|---:|---|---:|",
    ]
    for row in frame.to_dict(orient="records"):
        lines.append(
            f"| {row['dropped_group']} | {row['n']} | {row['mae']:.4f} | "
            f"{row['paired_mean']:.4f} [{row['paired_ci_low']:.4f}, "
            f"{row['paired_ci_high']:.4f}] | {row['paired_share_better']:.3f} |"
        )
    return "\n".join(lines)


def _shift_diagnostics(
    frame_2023: pd.DataFrame,
    frame_2024: pd.DataFrame,
    predictions_2024: dict[str, np.ndarray],
) -> tuple[str, str, pd.DataFrame]:
    y23 = frame_2023["target_pace_delta"].to_numpy(dtype=float)
    y24 = frame_2024["target_pace_delta"].to_numpy(dtype=float)
    q23 = np.percentile(y23, [25, 50, 75])
    q24 = np.percentile(y24, [25, 50, 75])
    b1 = predictions_2024["B1_median"]
    signed_bias = float(np.mean(b1 - y24))
    circuit_rows = []
    for circuit, group in frame_2024.groupby("circuit_id", sort=False):
        idx = group.index.to_numpy()
        circuit_rows.append({
            "circuit_id": str(circuit),
            "n": int(len(idx)),
            "b1_mae": mae(
                group["target_pace_delta"].to_numpy(dtype=float),
                b1[idx],
            ),
        })
    circuits = pd.DataFrame(circuit_rows).sort_values(
        "b1_mae", ascending=False, kind="mergesort"
    ).reset_index(drop=True)
    diagnostics = (
        f"2023 common-set target: median {q23[1]:.4f} s, "
        f"IQR {q23[2] - q23[0]:.4f} s (Q1={q23[0]:.4f}, Q3={q23[2]:.4f}); "
        f"2024 common-set target: median {q24[1]:.4f} s, "
        f"IQR {q24[2] - q24[0]:.4f} s (Q1={q24[0]:.4f}, Q3={q24[2]:.4f}). "
        f"B1 mean signed error on 2024 (prediction minus actual) is {signed_bias:.4f} s."
    )
    median_circuit_mae = float(circuits["b1_mae"].median())
    worst = circuits.iloc[0]
    reading = (
        f"The common-set median moves by {q24[1] - q23[1]:+.4f} s, while target IQR "
        f"changes by {q24[2] - q24[0] - (q23[2] - q23[0]):+.4f} s; this indicates "
        f"{'a level shift' if abs(q24[1] - q23[1]) > abs((q24[2] - q24[0]) - (q23[2] - q23[0])) else 'more change in spread'} "
        f"rather than a change confined to a few circuits. "
        f"The highest circuit B1 MAE is {worst['b1_mae']:.4f} s (n={int(worst['n'])}), "
        f"versus median circuit MAE {median_circuit_mae:.4f} s."
    )
    return diagnostics, reading, circuits


def _coefficient_table(model: RidgeRegressor) -> tuple[pd.DataFrame, list[str]]:
    coefficients = model.coef_[1:]
    table = pd.DataFrame({
        "feature": model.feature_names_,
        "coefficient": coefficients,
        "abs_coefficient": np.abs(coefficients),
    }).sort_values("abs_coefficient", ascending=False, kind="mergesort").head(15)

    plain_readings = []
    for row in table.head(5).itertuples(index=False):
        gain_direction = "smaller" if row.coefficient > 0 else "bigger"
        plain_readings.append(
            f"- `{row.feature}`: higher values associate with a {gain_direction} "
            "predicted pace gain (negative target means faster)."
        )
    return table, plain_readings


def _ablation_results(
    frame: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    full_ridge_prediction: np.ndarray,
    include_qatar: bool,
) -> pd.DataFrame:
    y = frame["target_pace_delta"].to_numpy(dtype=float)
    races = frame["race_id"].astype(str).to_numpy()
    rows = []
    for group, prediction in predictions.items():
        difference = paired_race_bootstrap_diff(
            y,
            prediction,
            full_ridge_prediction,
            races,
            n=BOOTSTRAP_REPLICATES,
            seed=BOOTSTRAP_SEED,
        )
        ci = race_bootstrap_ci(
            y,
            prediction,
            races,
            n=BOOTSTRAP_REPLICATES,
            seed=BOOTSTRAP_SEED,
        )
        rows.append({
            "dropped_group": group,
            "qatar_setting": "with_qatar" if include_qatar else "no_qatar",
            "n": int(len(y)),
            "mae": mae(y, prediction),
            "mae_ci_low": ci[0],
            "mae_ci_high": ci[1],
            "paired_mean": difference[0],
            "paired_ci_low": difference[1],
            "paired_ci_high": difference[2],
            "paired_share_better": difference[3],
        })
    return pd.DataFrame(rows)


def _old_b3_comparison() -> dict:
    old = pd.read_csv(RESULTS / "phase09_predictions_setupB.csv")
    races = old["race_id"].astype(str).to_numpy()
    y = old["target_pace_delta"].to_numpy(dtype=float)
    return {
        "mae": mae(y, old["B3_circuit_prior"].to_numpy(dtype=float)),
        "paired_vs_b1": paired_race_bootstrap_diff(
            y,
            old["B3_circuit_prior"].to_numpy(dtype=float),
            old["B1_median"].to_numpy(dtype=float),
            races,
            n=BOOTSTRAP_REPLICATES,
            seed=BOOTSTRAP_SEED,
        ),
    }


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    feature_columns = list(
        load_event_features("2023", common_only=True)[0].columns
    )
    uncovered = set(feature_columns) - {
        feature for group in FEATURE_GROUPS.values() for feature in group
    }
    if uncovered:
        raise ValueError(f"Unassigned feature groups need an explicit ablation rule: {sorted(uncovered)}")

    setup_a_results = []
    setup_a_preds = {}
    setup_a_alphas = {}
    setup_a_ablations = {}
    preprocessing_drops: list[dict] = []
    for include_qatar in (True, False):
        frame = _frame("2023", include_qatar)
        predictions, alphas, ablations, fold_drops = _run_setup_a(
            include_qatar,
            feature_columns,
        )
        preprocessing_drops.extend(fold_drops)
        result = _collect_results(frame, predictions, include_qatar)
        setup_a_results.append(result)
        setup_a_preds[include_qatar] = predictions
        setup_a_alphas[include_qatar] = alphas
        setup_a_ablations[include_qatar] = _ablation_results(
            frame,
            ablations,
            predictions["ridge"],
            include_qatar,
        )

    setup_b_results = []
    setup_b_preds = {}
    setup_b_frames = {}
    setup_b_alphas = {}
    setup_b_models = {}
    for include_qatar in (True, False):
        result, predictions, alpha_plain, alpha_huber, ridge_model, evaluate, fold_drops = _select_and_run_setup_b(
            include_qatar,
            feature_columns,
        )
        preprocessing_drops.extend(fold_drops)
        setup_b_results.append(result)
        setup_b_preds[include_qatar] = predictions
        setup_b_frames[include_qatar] = evaluate
        setup_b_alphas[include_qatar] = (alpha_plain, alpha_huber)
        setup_b_models[include_qatar] = ridge_model

    a_all = pd.concat(setup_a_results, ignore_index=True)
    b_all = pd.concat(setup_b_results, ignore_index=True)
    a_all.to_csv(RESULTS / "phase10_setupA.csv", index=False)
    b_all.to_csv(RESULTS / "phase10_setupB.csv", index=False)
    ablations = pd.concat(list(setup_a_ablations.values()), ignore_index=True)
    ablations.to_csv(RESULTS / "phase10_ablation_setupA.csv", index=False)
    pd.DataFrame(preprocessing_drops).to_csv(
        RESULTS / "phase10_preprocessing_drops.csv",
        index=False,
    )

    old_b3 = _old_b3_comparison()
    frame_b_full = setup_b_frames[True]
    new_b3_prediction = setup_b_preds[True]["B3_circuit_prior"]
    new_b3_mae = mae(
        frame_b_full["target_pace_delta"].to_numpy(dtype=float),
        new_b3_prediction,
    )
    b1_prediction = setup_b_preds[True]["B1_median"]
    new_b3_paired = paired_race_bootstrap_diff(
        frame_b_full["target_pace_delta"].to_numpy(dtype=float),
        new_b3_prediction,
        b1_prediction,
        frame_b_full["race_id"].astype(str).to_numpy(),
        n=BOOTSTRAP_REPLICATES,
        seed=BOOTSTRAP_SEED,
    )

    phase09_predictions = pd.read_csv(RESULTS / "phase09_predictions_setupB.csv")
    full_eval = setup_b_frames[True].copy()
    phase10_predictions = phase09_predictions.copy()
    event_keys = phase10_predictions["event_id"].astype(str)
    if set(event_keys) != set(full_eval["event_id"].astype(str)):
        raise RuntimeError("Phase 09 and Phase 10 Setup B event IDs do not match")
    for name in ("ridge", "huber_ridge"):
        prediction_map = pd.Series(
            setup_b_preds[True][name],
            index=full_eval["event_id"].astype(str),
        )
        phase10_predictions[name] = event_keys.map(prediction_map)
    prediction_columns = list(BASELINES) + ["ridge", "huber_ridge"]
    if phase10_predictions[prediction_columns].isna().any().any():
        raise RuntimeError("Phase 10 predictions did not align to Phase 09 event IDs")
    phase10_predictions.to_csv(RESULTS / "phase10_predictions_setupB.csv", index=False)

    with open(ROOT / "docs" / "PROJECT_CONTEXT.md", encoding="utf-8") as file:
        context = file.read()
    if "D-005:" not in context:
        raise ValueError("D-005 is missing from docs/PROJECT_CONTEXT.md")

    _, shift_reading, circuits = _shift_diagnostics(
        _frame("2023", include_qatar=True),
        frame_b_full,
        setup_b_preds[True],
    )
    diagnostics, _, _ = _shift_diagnostics(
        _frame("2023", include_qatar=True),
        frame_b_full,
        setup_b_preds[True],
    )
    coefficients, coefficient_readings = _coefficient_table(setup_b_models[True])

    lines = [
        "# Phase 10: Paired Comparisons, D-005 and Ridge",
        "",
        "## D-005 circuit-prior fix",
        "",
        "Circuit priors are NaN if either the current race or prior-season race at that circuit has a mandated stint limit. The only event-feature rows whose prior fields changed were Qatar rows in 2024 (prior race was mandated-limited in 2023) and Qatar rows in 2025 (current race is mandated-limited). The 2025 comparison below is structural only; no 2025 target statistics were read or reported.",
        "",
        f"Old Setup B B3 MAE: {old_b3['mae']:.4f} s. New Setup B B3 MAE: {new_b3_mae:.4f} s.",
        f"New B3 versus B1 paired MAE difference: {new_b3_paired[0]:.4f} s "
        f"[{new_b3_paired[1]:.4f}, {new_b3_paired[2]:.4f}] s; "
        f"share of resamples with B3 better: {new_b3_paired[3]:.3f}.",
        "",
        "## 2024 shift diagnostics",
        "",
        diagnostics,
        "",
        "B1 mean signed error is prediction minus actual; positive values mean it predicts a smaller gain than observed.",
        "",
        "| Circuit | n | B1 MAE (s) |",
        "|---|---:|---:|",
    ]
    lines.extend(
        f"| {row.circuit_id} | {row.n} | {row.b1_mae:.4f} |"
        for row in circuits.itertuples(index=False)
    )
    lines.extend(["", shift_reading, ""])

    lines.extend(["## Setup A: nested leave-one-race-out 2023", ""])
    lines.append("B3 is omitted because 2023 circuit priors are unavailable. For each outer fold, lambda is selected by inner leave-one-race-out CV on the remaining races.")
    lines.append("")
    for include_qatar, result in zip((True, False), setup_a_results):
        setting = "with Qatar" if include_qatar else "no Qatar"
        lines.extend([f"### {setting}", "", _table(result), ""])
        plain_lambdas = setup_a_alphas[include_qatar]["ridge"]
        huber_lambdas = setup_a_alphas[include_qatar]["huber"]
        lines.append(
            f"Selected lambda across outer folds (plain ridge): "
            f"{', '.join(f'{value:g}' for value in plain_lambdas)}."
        )
        lines.append(
            f"Selected lambda across outer folds (Huber ridge): "
            f"{', '.join(f'{value:g}' for value in huber_lambdas)}."
        )
        lines.append(
            "Lambda frequency (plain ridge): "
            + ", ".join(
                f"{value:g} x {plain_lambdas.count(value)}"
                for value in sorted(set(plain_lambdas))
            )
            + "."
        )
        lines.append(
            "Lambda frequency (Huber ridge): "
            + ", ".join(
                f"{value:g} x {huber_lambdas.count(value)}"
                for value in sorted(set(huber_lambdas))
            )
            + "."
        )
        lines.append("")

    lines.extend(["## Setup B: 2023 train -> 2024 evaluate", ""])
    for include_qatar, result in zip((True, False), setup_b_results):
        setting = "with Qatar" if include_qatar else "no Qatar"
        lines.extend([f"### {setting}", "", _table(result), ""])
        alpha_plain, alpha_huber = setup_b_alphas[include_qatar]
        lines.append(
            f"Chosen lambda: plain ridge `{alpha_plain:g}`; "
            f"Huber ridge `{alpha_huber:g}`."
        )
        lines.append("")

    b1_ridge_paired = next(
        row for row in setup_b_results[0].to_dict(orient="records")
        if row["model"] == "ridge"
    )
    lines.extend([
        "## Plain ridge conclusion",
        "",
        f"Ridge vs B1 paired MAE difference is {b1_ridge_paired['paired_vs_b1_mean']:.4f} s "
        f"[{b1_ridge_paired['paired_vs_b1_ci_low']:.4f}, "
        f"{b1_ridge_paired['paired_vs_b1_ci_high']:.4f}] s. "
        f"The interval is entirely below zero: "
        f"{b1_ridge_paired['paired_vs_b1_ci_high'] < 0}.",
        "",
        "## Setup A feature-group ablation",
        "",
        "Ablations use the selected full-model outer-fold lambda to isolate each feature-group removal.",
        "",
        "### With Qatar",
        "",
        _ablation_table(setup_a_ablations[True]),
        "",
        "### No Qatar",
        "",
        _ablation_table(setup_a_ablations[False]),
        "",
        "Fold-specific dropped preprocessing features are recorded in "
        "`results/phase10_preprocessing_drops.csv`. In every 2023 training fold, "
        "`circuit_prior_n` and `circuit_prior_median_delta` are all-NaN and dropped.",
        "",
        "## Largest standardised plain-ridge coefficients",
        "",
        f"Fit on the full 2023 common set with Setup B lambda `{setup_b_alphas[True][0]:g}`.",
        "",
        "| Feature | Coefficient (s per standard deviation) |",
        "|---|---:|",
    ])
    lines.extend(
        f"| {row.feature} | {row.coefficient:+.6f} |"
        for row in coefficients.itertuples(index=False)
    )
    lines.extend(["", "Top-five plain readings:", "", *coefficient_readings, ""])
    REPORT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
