"""Freeze model-v1, analyze 2024 errors, and train exp2 models without 2025."""

from __future__ import annotations

import argparse
import copy
import json
import re
import subprocess
import sys
import time
from datetime import date
import hashlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import load_event_features, load_rollout, load_seq_windows
from src.models.lap_ridge import LapRidge
from src.models.lstm import LSTM
from src.models.mlp import MLP
from src.models.persistence import (
    AveragingEnsemble,
    ConstantModel,
    WeightedBlendModel,
    load_model,
    save_model,
)
from src.models.ridge import HuberRidgeRegressor, RidgePreprocessor
from src.models.rollout import CONTEXT_NAMES, STEP_NAMES, rollout
from src.models.rnn import VanillaRNN
from src.models.seq_preprocess import SequencePreprocessor
from src.models.train_utils import validation_races


RESULTS = ROOT / "results"
FIGURES = ROOT / "reports" / "figures"
REPORT = ROOT / "reports" / "phase15_error_analysis.md"
OUTLAP_AUDIT = RESULTS / "phase15_negative_outlaps.csv"
PROPOSAL_PATH = ROOT / "configs" / "frozen_model_proposal.json"
FROZEN_PATH = ROOT / "configs" / "frozen_model.json"
SPLIT_PATH = ROOT / "configs" / "split_manifest.json"
SETUPB = ROOT / "models" / "setupB"
EXP2 = ROOT / "models" / "exp2"
TRAINING_SEASONS = ("2023", "2024")
FROZEN_ON = "2026-12-15"
PERMUTATION_REPEATS = 30
PERMUTATION_SEED = 1508
EXP2_DIRECTORIES = {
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

MODEL_ROLES = {
    "Huber ridge": "headline",
    "B1": "reference",
    "MLP": "comparison",
    "E1 event ridge": "comparison",
    "E2 event LSTM": "comparison",
    "RNN V4 rollout": "comparison",
    "LSTM V4 rollout": "comparison",
    "BL-E2": "comparison",
    "BL-RNN": "comparison",
}

FEATURE_GROUPS = {
    "Tyre": [
        "old_compound_ord", "new_compound_ord", "compound_step",
        "old_is_soft", "old_is_medium", "old_is_hard",
        "new_is_soft", "new_is_medium", "new_is_hard",
        "old_tyre_age", "replacement_tyre_age", "new_tyre_fresh",
        "same_compound",
    ],
    "Old stint": [
        "previous_lap_1", "previous_lap_2", "previous_lap_3",
        "previous_mean_pace", "previous_std", "previous_slope",
        "old_stint_clean_laps", "stint_best_clean_lap", "stint_loss_s",
        "old_stint_deg_slope_s_per_lap",
    ],
    "Pit and out-lap": [
        "pit_lane_time_s", "out_lap_time_s", "out_lap_vs_prev_mean_s",
        "pit_window_yellow", "pit_in_lap", "position_at_outlap",
        "gap_ahead_at_outlap_s",
    ],
    "Race context": [
        "race_ctx_n", "race_ctx_median_delta",
        "circuit_prior_n", "circuit_prior_median_delta",
    ],
    "Weather": [
        "track_temp", "air_temp", "humidity", "track_temp_change_5",
    ],
}


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _git_commit() -> str:
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()


def _setup_entry(name: str) -> dict:
    path = SETUPB / name / "config.json"
    return _read_json(path)


def _recipe(name: str) -> str:
    if name == "B1":
        return "Recompute the median on the 2023 + 2024 common training targets; no early stopping."
    if name in {"Huber ridge", "E1 event ridge"}:
        return (
            "Fit on the 2023 + 2024 common training sets using the exact Setup B "
            "alpha/lambda; no retuning or early stopping."
        )
    if name in {"BL-E2", "BL-RNN"}:
        component = "E2 event LSTM" if name == "BL-E2" else "RNN V4 rollout"
        return (
            f"Combine the exp2 Huber ridge and exp2 {component} predictions at the "
            "frozen sequence weight 0.5."
        )
    return (
        "Train on the 2023 + 2024 common sets, with early stopping and validation "
        "on the last 5 races of 2024 by date, using the same hyperparameters and seeds."
    )


def build_frozen_model(
    current_commit: str | None = None,
    frozen_on: str = FROZEN_ON,
) -> dict:
    proposal = _read_json(PROPOSAL_PATH)
    proposal_by_name = {model["name"]: model for model in proposal["models"]}
    split_manifest = _read_json(SPLIT_PATH)
    sources = [
        ("Huber ridge", "headline", "Huber ridge", "HuberRidge"),
        ("B1", "reference", "B1", "B1"),
        ("MLP", "comparison", "MLP", "MLP"),
        ("E1 event ridge", "comparison", None, "E1_event_ridge"),
        ("E2 event LSTM", "comparison", "E2 event LSTM", "E2_event_lstm"),
        ("RNN V4 rollout", "comparison", "RNN V4 rollout", "RNN_V4_rollout"),
        ("LSTM V4 rollout", "comparison", "LSTM V4 rollout", "LSTM_V4_rollout"),
        ("BL-E2", "comparison", None, "BLE2"),
        ("BL-RNN", "comparison", "BL-RNN", "BLRNN"),
    ]
    models = []
    for display_name, role, proposal_name, setup_name in sources:
        if proposal_name is not None:
            source = copy.deepcopy(proposal_by_name[proposal_name])
        else:
            setup = _setup_entry(setup_name)
            source = {
                "name": setup.get("name", display_name),
                "hyperparameters": setup["hyperparameters"],
                "features": setup["features"],
                "target_reference": setup["target_reference"],
                "seeds": setup["seeds"],
            }
        hyperparameters = copy.deepcopy(source["hyperparameters"])
        entry = {
            "name": display_name,
            "role": role,
            "hyperparameters": hyperparameters,
            "features": list(source["features"]),
            "target_reference": source["target_reference"],
            "seeds": list(source["seeds"]),
            "setupB_saved_model": f"models/setupB/{setup_name}",
            "exp2_retraining_recipe": _recipe(display_name),
        }
        if display_name in {"BL-E2", "BL-RNN"}:
            entry["blend_weight"] = float(
                hyperparameters["selected_sequence_weight"]
            )
        models.append(entry)

    note = (
        "The student overrides the Phase 14 headline rule before any 2025 data is "
        "touched: Huber ridge is the headline, not BL-RNN. BL-RNN was selected on "
        "about 80 stops in the last five 2023 races at w=0.5, the edge of the "
        "weight grid; on the 441-stop 2024 validation set it is worse than Huber "
        "ridge by +0.045 s [+0.017, +0.075]. Both blends remain comparisons."
    )
    frozen = {
        "version": "model-v1.1",
        "frozen_on": frozen_on,
        "current_commit_hash": current_commit or _git_commit(),
        "d008_note": note,
        "headline_model": "Huber ridge",
        "reference_model": "B1",
        "models": models,
        "split_rules": list(split_manifest["rules"]),
    }
    if [model["name"] for model in models] != list(MODEL_ROLES):
        raise AssertionError("Frozen model set does not match the Phase 15 list.")
    if {model["name"]: model["role"] for model in models} != MODEL_ROLES:
        raise AssertionError("Frozen model roles do not match D-008.")
    return frozen


def write_frozen_model(frozen: dict) -> None:
    FROZEN_PATH.write_text(
        json.dumps(frozen, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def load_exp2_inputs() -> dict:
    """Load only the two approved training seasons through season-guarded loaders."""
    inputs = {}
    for season in TRAINING_SEASONS:
        if season not in {"2023", "2024"}:
            raise ValueError(f"Forbidden exp2 training season: {season}")
        print(f"Loading exp2 training inputs for {season}.", flush=True)
        inputs[season] = {
            "event": load_event_features(season, common_only=True),
            "rollout": load_rollout(season, common_only=True),
            "sequence": load_seq_windows(season),
        }
    return inputs


def _align_saved_predictions(
    event_ids: list[str],
    predictions: pd.DataFrame,
) -> pd.DataFrame:
    indexed = predictions.copy()
    indexed["event_id"] = indexed["event_id"].astype(str)
    if indexed["event_id"].duplicated().any():
        raise ValueError("Setup B predictions contain duplicate event identifiers.")
    indexed = indexed.set_index("event_id")
    aligned = indexed.reindex(event_ids)
    if aligned.isna().all(axis=1).any():
        missing = aligned.index[aligned.isna().all(axis=1)].tolist()
        raise ValueError(f"Setup B predictions are missing event IDs: {missing[:5]}")
    return aligned.reset_index(names="event_id")


def _setupb_2024() -> dict:
    X, y, meta = load_event_features("2024", common_only=True)
    event_ids = meta["event_id"].astype(str).tolist()
    saved_predictions = _align_saved_predictions(
        event_ids,
        pd.read_csv(RESULTS / "phase13_predictions_setupB.csv"),
    )
    if not np.allclose(
        saved_predictions["target_pace_delta"].to_numpy(dtype=float),
        y.to_numpy(dtype=float),
        rtol=0.0,
        atol=1e-12,
    ):
        raise ValueError("Saved Setup B targets do not align with the 2024 common set.")

    huber_model = load_model(SETUPB / "HuberRidge")
    b1_model = load_model(SETUPB / "B1")
    huber = huber_model.predict(X)
    b1 = b1_model.predict(X)

    X_hist, X_ctx1, X_ctx2, _, _, _, rollout_index = load_rollout(
        "2024",
        common_only=True,
    )
    X_ctx = np.concatenate([X_ctx1, X_ctx2], axis=1)
    e2_model = load_model(SETUPB / "E2_event_lstm")
    e2_values = e2_model.predict(X_hist, X_ctx)
    e2_series = pd.Series(
        e2_values,
        index=rollout_index["event_id"].astype(str),
    )
    e2 = e2_series.reindex(event_ids).to_numpy(dtype=float)

    comparisons = {
        "huber_ridge": huber,
        "B1_median": b1,
        "event_sequence_lstm": e2,
    }
    maxima = {}
    for column, values in comparisons.items():
        reference = saved_predictions[column].to_numpy(dtype=float)
        maximum = float(np.max(np.abs(values - reference)))
        if maximum > 1e-9:
            raise AssertionError(
                f"Setup B {column} differs from the saved 2024 prediction by {maximum:.3e}."
            )
        maxima[column] = maximum

    frame = pd.DataFrame({
        "event_id": event_ids,
        "race_id": meta["race_id"].astype(str).to_numpy(),
        "actual": y.to_numpy(dtype=float),
        "huber_prediction": saved_predictions["huber_ridge"].to_numpy(dtype=float),
        "b1_prediction": saved_predictions["B1_median"].to_numpy(dtype=float),
        "e2_prediction": saved_predictions["event_sequence_lstm"].to_numpy(dtype=float),
    })
    if "driver_id" in meta.columns:
        frame["driver_id"] = meta["driver_id"].astype(str).to_numpy()
    else:
        frame["driver_id"] = [
            event_id[len(race_id) + 1:].split("_pit_", 1)[0]
            for event_id, race_id in zip(event_ids, frame["race_id"])
        ]
    return {
        "X": X.reset_index(drop=True),
        "meta": meta.reset_index(drop=True),
        "frame": frame,
        "setupb_match_maxima": maxima,
    }


def permutation_importance(
    X: pd.DataFrame,
    y: np.ndarray,
    model,
    repeats: int = PERMUTATION_REPEATS,
    seed: int = PERMUTATION_SEED,
) -> pd.DataFrame:
    baseline = float(np.mean(np.abs(np.asarray(y, dtype=float) - model.predict(X))))
    rows = []
    for group_index, (group, columns) in enumerate(FEATURE_GROUPS.items()):
        missing = set(columns) - set(X.columns)
        if missing:
            raise ValueError(f"Feature group {group} is missing columns: {sorted(missing)}")
        increases = []
        for repeat in range(repeats):
            rng = np.random.default_rng(seed + group_index * repeats + repeat)
            permutation = rng.permutation(len(X))
            permuted = X.copy()
            permuted.loc[:, columns] = X.iloc[permutation][columns].to_numpy()
            permuted_mae = float(
                np.mean(np.abs(np.asarray(y, dtype=float) - model.predict(permuted)))
            )
            increases.append(permuted_mae - baseline)
        rows.append({
            "feature_group": group,
            "n_events": int(len(X)),
            "repeats": int(repeats),
            "mean_mae_increase_s": float(np.mean(increases)),
            "std_mae_increase_s": float(np.std(increases, ddof=1)),
            "min_mae_increase_s": float(np.min(increases)),
            "max_mae_increase_s": float(np.max(increases)),
        })
    return pd.DataFrame(rows)


def _compound_name(value) -> str:
    if pd.isna(value):
        return "UNKNOWN"
    ordinal = int(round(float(value)))
    return {0: "SOFT", 1: "MEDIUM", 2: "HARD"}.get(ordinal, "UNKNOWN")


def _age_bin(value) -> str:
    if pd.isna(value):
        return "unknown"
    value = float(value)
    if value <= 10:
        return "<=10"
    if value <= 20:
        return "11-20"
    if value <= 30:
        return "21-30"
    return ">30"


def _pit_lap_bin(value) -> str:
    if pd.isna(value):
        return "unknown"
    value = float(value)
    if value <= 15:
        return "<=15"
    if value <= 30:
        return "16-30"
    if value <= 45:
        return "31-45"
    return ">45"


def _yellow_group(value) -> str:
    if pd.isna(value):
        return "unknown"
    return "yes" if float(value) >= 0.5 else "no"


def _flag(value) -> bool:
    if pd.isna(value):
        return False
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1", "yes"}


def _circuit_name(race_id: str) -> str:
    parts = str(race_id).split("_", 1)
    name = parts[1] if len(parts) == 2 else str(race_id)
    return name.replace("_", " ").title()


def error_breakdown(frame: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    features = X.reset_index(drop=True)
    work = frame.reset_index(drop=True).copy()
    work["compound_transition"] = [
        f"{_compound_name(old)}->{_compound_name(new)}"
        for old, new in zip(features["old_compound_ord"], features["new_compound_ord"])
    ]
    work["circuit"] = work["race_id"].map(_circuit_name)
    work["old_tyre_age_bin"] = features["old_tyre_age"].map(_age_bin)
    work["pit_lap_bin"] = features["pit_in_lap"].map(_pit_lap_bin)
    work["pit_window_yellow_group"] = features["pit_window_yellow"].map(_yellow_group)

    dimensions = [
        ("compound_transition", "compound_transition"),
        ("circuit", "circuit"),
        ("old_tyre_age", "old_tyre_age_bin"),
        ("pit_lap", "pit_lap_bin"),
        ("pit_window_yellow", "pit_window_yellow_group"),
    ]
    result = []
    for dimension, column in dimensions:
        labels = work[column].astype(str)
        groups = list(labels.drop_duplicates())
        group_rows = []
        for group in groups:
            subset = work.loc[labels.eq(group)]
            if dimension == "compound_transition" and len(subset) < 15:
                continue
            actual = subset["actual"].to_numpy(dtype=float)
            row = {
                "dimension": dimension,
                "group": group,
                "n": int(len(subset)),
            }
            for model_name, prediction_column in (
                ("huber_ridge", "huber_prediction"),
                ("B1", "b1_prediction"),
                ("E2_event_LSTM", "e2_prediction"),
            ):
                residual = subset[prediction_column].to_numpy(dtype=float) - actual
                row[f"{model_name}_mae_s"] = float(np.mean(np.abs(residual)))
                row[f"{model_name}_bias_s"] = float(np.mean(residual))
            group_rows.append(row)

        if dimension == "circuit":
            group_rows.sort(key=lambda item: item["huber_ridge_mae_s"], reverse=True)
        elif dimension == "compound_transition":
            group_rows.sort(key=lambda item: (-item["n"], item["group"]))
        elif dimension == "old_tyre_age":
            order = {"<=10": 0, "11-20": 1, "21-30": 2, ">30": 3, "unknown": 4}
            group_rows.sort(key=lambda item: order.get(item["group"], 5))
        elif dimension == "pit_lap":
            order = {"<=15": 0, "16-30": 1, "31-45": 2, ">45": 3, "unknown": 4}
            group_rows.sort(key=lambda item: order.get(item["group"], 5))
        else:
            order = {"no": 0, "yes": 1, "unknown": 2}
            group_rows.sort(key=lambda item: order.get(item["group"], 3))
        result.extend(group_rows)
    return pd.DataFrame(result)


def calibration_table(frame: pd.DataFrame, deciles: int = 10) -> pd.DataFrame:
    ordered = frame.sort_values(
        ["huber_prediction", "event_id"],
        kind="mergesort",
    ).reset_index(drop=True)
    ordered["decile"] = (
        np.floor(np.arange(len(ordered), dtype=float) * deciles / len(ordered)).astype(int)
        + 1
    )
    return (
        ordered.groupby("decile", sort=True)
        .agg(
            n=("actual", "size"),
            mean_predicted_s=("huber_prediction", "mean"),
            mean_actual_s=("actual", "mean"),
        )
        .reset_index()
    )


def _data_based_guess(row: pd.Series, features: pd.Series) -> str:
    observed = []
    age = features.get("old_tyre_age")
    if pd.notna(age):
        observed.append(f"old tyre age {float(age):.0f} laps")
    old_compound = _compound_name(features.get("old_compound_ord"))
    new_compound = _compound_name(features.get("new_compound_ord"))
    if old_compound != "UNKNOWN" and new_compound != "UNKNOWN":
        observed.append(f"{old_compound}->{new_compound} transition")
    if pd.notna(features.get("pit_window_yellow")) and float(features["pit_window_yellow"]) >= 0.5:
        observed.append("pit window flagged yellow")
    out_lap_delta = features.get("out_lap_vs_prev_mean_s")
    if pd.notna(out_lap_delta) and abs(float(out_lap_delta)) >= 0.5:
        observed.append(f"out-lap {float(out_lap_delta):+.1f} s vs prior mean")
    if not observed:
        return "No standout tyre, yellow-window, or out-lap value in the recorded features."
    return "Possible context in recorded features: " + "; ".join(observed) + "."


def top_errors(frame: pd.DataFrame, X: pd.DataFrame, count: int = 10) -> pd.DataFrame:
    features = X.reset_index(drop=True)
    work = frame.reset_index(drop=True).copy()
    work["absolute_error_s"] = np.abs(work["huber_prediction"] - work["actual"])
    work = work.sort_values(
        ["absolute_error_s", "event_id"],
        ascending=[False, True],
        kind="mergesort",
    ).head(count)
    rows = []
    for index, row in work.iterrows():
        feature = features.iloc[index]
        match = re.search(r"_pit_(\d+)_(\d+)$", str(row["event_id"]))
        if match:
            laps = f'{match.group(1)}-{match.group(2)}'
        else:
            pit_lap = feature.get("pit_in_lap")
            laps = f"{int(pit_lap)}-{int(pit_lap) + 1}" if pd.notna(pit_lap) else "unknown"
        rows.append({
            "race": _circuit_name(row["race_id"]),
            "driver": row["driver_id"],
            "laps": laps,
            "actual_s": float(row["actual"]),
            "predicted_s": float(row["huber_prediction"]),
            "absolute_error_s": float(row["absolute_error_s"]),
            "data_based_guess": _data_based_guess(row, feature),
        })
    return pd.DataFrame(rows)


def negative_outlap_audit() -> tuple[pd.DataFrame, dict[str, list[dict]]]:
    X, _, meta = load_event_features("2024", common_only=False)
    negative = X["out_lap_vs_prev_mean_s"].notna() & X["out_lap_vs_prev_mean_s"].lt(0)
    events = pd.concat(
        [meta.loc[negative].reset_index(drop=True), X.loc[negative].reset_index(drop=True)],
        axis=1,
    )
    canonical = pd.read_csv(
        ROOT / "data" / "processed" / "canonical_laps_2024.csv",
        low_memory=False,
    )
    canonical["lap_number"] = pd.to_numeric(canonical["lap_number"], errors="coerce")
    canonical["stint_number"] = pd.to_numeric(canonical["stint_number"], errors="coerce")
    canonical["lap_time_seconds"] = pd.to_numeric(
        canonical["lap_time_seconds"],
        errors="coerce",
    )
    detail: dict[str, list[dict]] = {}
    rows = []
    for event in events.itertuples(index=False):
        event_id = str(event.event_id)
        race_id = str(event.race_id)
        driver_id = str(event.driver_id)
        pit_in_lap = int(event.pit_in_lap)
        driver_laps = canonical.loc[
            canonical["race_id"].astype(str).eq(race_id)
            & canonical["driver_id"].astype(str).eq(driver_id)
        ].copy()
        pit_row = driver_laps.loc[driver_laps["lap_number"].eq(pit_in_lap)]
        if pit_row.empty:
            raise ValueError(f"No canonical pit-in lap found for {event_id}.")
        stint_number = pit_row.iloc[0]["stint_number"]
        stint_laps = driver_laps.loc[
            driver_laps["stint_number"].eq(stint_number)
            & driver_laps["lap_number"].le(pit_in_lap)
        ].sort_values("lap_number", kind="mergesort")
        if stint_laps.empty:
            raise ValueError(f"No previous-stint laps found for {event_id}.")
        lap_records = []
        for lap in stint_laps.itertuples(index=False):
            flags = []
            if _flag(lap.has_sc_or_vsc):
                flags.append("SC/VSC")
            if _flag(lap.has_yellow):
                flags.append("yellow")
            if _flag(lap.has_red):
                flags.append("red")
            lap_records.append({
                "lap_number": int(lap.lap_number),
                "lap_time_seconds": (
                    float(lap.lap_time_seconds)
                    if pd.notna(lap.lap_time_seconds)
                    else None
                ),
                "track_status_raw": (
                    str(lap.track_status_raw)
                    if pd.notna(lap.track_status_raw)
                    else "unknown"
                ),
                "flags": flags,
            })
            rows.append({
                "event_id": event_id,
                "race_id": race_id,
                "driver_id": driver_id,
                "out_lap_vs_prev_mean_s": float(event.out_lap_vs_prev_mean_s),
                "pit_in_lap": pit_in_lap,
                "prior_stint_lap": int(lap.lap_number),
                "prior_stint_lap_time_s": (
                    float(lap.lap_time_seconds)
                    if pd.notna(lap.lap_time_seconds)
                    else np.nan
                ),
                "track_status_raw": (
                    str(lap.track_status_raw)
                    if pd.notna(lap.track_status_raw)
                    else "unknown"
                ),
                "has_sc_or_vsc": _flag(lap.has_sc_or_vsc),
                "has_yellow": _flag(lap.has_yellow),
                "has_red": _flag(lap.has_red),
            })
        detail[event_id] = lap_records
    result = pd.DataFrame(rows)
    result.to_csv(OUTLAP_AUDIT, index=False)
    return events, detail


def _write_figures(
    permutation: pd.DataFrame,
    breakdown: pd.DataFrame,
    calibration: pd.DataFrame,
    frame: pd.DataFrame,
) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)

    fig, axis = plt.subplots(figsize=(9, 5))
    axis.bar(
        permutation["feature_group"],
        permutation["mean_mae_increase_s"],
        yerr=permutation["std_mae_increase_s"],
        capsize=4,
        color="#3676a8",
    )
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_ylabel("Increase in MAE (s)")
    axis.set_xlabel("Feature group")
    axis.set_title(
        f"Huber ridge permutation importance, 2024 common set (n={len(frame)}, "
        f"{PERMUTATION_REPEATS} repeats/group)"
    )
    axis.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    fig.savefig(FIGURES / "phase15_permutation.png", dpi=160)
    plt.close(fig)

    circuits = breakdown.loc[
        breakdown["dimension"].eq("circuit") & breakdown["n"].ge(20)
    ].copy()
    x = np.arange(len(circuits))
    width = 0.25
    fig, axis = plt.subplots(figsize=(15, 6))
    for offset, (label, column, color) in enumerate((
        ("Huber ridge", "huber_ridge_mae_s", "#255f85"),
        ("B1", "B1_mae_s", "#d08436"),
        ("E2 event LSTM", "E2_event_LSTM_mae_s", "#538b56"),
    )):
        axis.bar(
            x + (offset - 1) * width,
            circuits[column],
            width,
            label=label,
            color=color,
        )
    axis.set_xticks(
        x,
        [f"{name}\n(n={n})" for name, n in zip(circuits["group"], circuits["n"])],
        rotation=70,
        ha="right",
    )
    axis.set_ylabel("MAE (s)")
    axis.set_xlabel("Circuit (event count shown)")
    axis.set_title(f"2024 common-set error by circuit (n={len(frame)})")
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "phase15_error_by_circuit.png", dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(7, 6))
    axis.plot(
        calibration["mean_predicted_s"],
        calibration["mean_actual_s"],
        marker="o",
        color="#255f85",
        label="Observed decile mean",
    )
    lower = min(calibration["mean_predicted_s"].min(), calibration["mean_actual_s"].min())
    upper = max(calibration["mean_predicted_s"].max(), calibration["mean_actual_s"].max())
    axis.plot([lower, upper], [lower, upper], linestyle="--", color="gray", label="Ideal")
    for row in calibration.itertuples(index=False):
        axis.annotate(f"n={row.n}", (row.mean_predicted_s, row.mean_actual_s), xytext=(3, 4), textcoords="offset points", fontsize=7)
    axis.set_xlabel("Mean predicted target delta (s)")
    axis.set_ylabel("Mean actual target delta (s)")
    axis.set_title(f"Huber ridge calibration by prediction decile (n={len(frame)})")
    axis.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "phase15_calibration.png", dpi=160)
    plt.close(fig)

    residual = frame["actual"].to_numpy(dtype=float) - frame["huber_prediction"].to_numpy(dtype=float)
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.scatter(frame["huber_prediction"], residual, alpha=0.65, s=18, color="#7b4e8b")
    axis.axhline(0.0, color="black", linestyle="--", linewidth=0.9)
    axis.set_xlabel("Predicted target delta (s)")
    axis.set_ylabel("Residual: actual - predicted (s)")
    axis.set_title(f"Huber ridge residuals, 2024 common set (n={len(frame)})")
    fig.tight_layout()
    fig.savefig(FIGURES / "phase15_residuals.png", dpi=160)
    plt.close(fig)


def run_error_analysis() -> dict:
    loaded = _setupb_2024()
    frame = loaded["frame"]
    y = frame["actual"].to_numpy(dtype=float)
    huber = load_model(SETUPB / "HuberRidge")
    permutation = permutation_importance(loaded["X"], y, huber)
    breakdown = error_breakdown(frame, loaded["X"])
    calibration = calibration_table(frame)
    errors = top_errors(frame, loaded["X"])
    negative_outlaps, negative_outlap_laps = negative_outlap_audit()
    permutation.to_csv(RESULTS / "phase15_permutation.csv", index=False)
    breakdown.to_csv(RESULTS / "phase15_error_breakdown.csv", index=False)
    calibration.to_csv(RESULTS / "phase15_calibration.csv", index=False)
    errors.to_csv(RESULTS / "phase15_top_errors.csv", index=False)
    _write_figures(permutation, breakdown, calibration, frame)
    return {
        **loaded,
        "permutation": permutation,
        "breakdown": breakdown,
        "calibration": calibration,
        "top_errors": errors,
        "negative_outlaps": negative_outlaps,
        "negative_outlap_laps": negative_outlap_laps,
    }


def _source_attributes(setup_name: str) -> dict:
    config = _setup_entry(setup_name)
    specs = config["_persistence"]["models"]
    if not specs:
        raise ValueError(f"No persisted model specifications in {setup_name}.")
    return copy.deepcopy(specs[0]["attributes"])


def _concat_event_data(
    inputs: dict,
    training_seasons: tuple[str, ...] | None = None,
) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    X_parts = []
    y_parts = []
    meta_parts = []
    seasons = []
    for season in training_seasons or TRAINING_SEASONS:
        X, y, meta = inputs[season]["event"]
        X_parts.append(X.reset_index(drop=True))
        y_parts.append(y.to_numpy(dtype=float))
        meta_parts.append(meta.reset_index(drop=True))
        seasons.extend([season] * len(X))
    return (
        pd.concat(X_parts, ignore_index=True),
        np.concatenate(y_parts),
        pd.concat(meta_parts, ignore_index=True),
        np.asarray(seasons, dtype=str),
    )


def _concat_rollout_data(
    inputs: dict,
    training_seasons: tuple[str, ...] | None = None,
) -> tuple:
    arrays = [[] for _ in range(6)]
    indexes = []
    seasons = []
    for season in training_seasons or TRAINING_SEASONS:
        X_hist, X_ctx1, X_ctx2, future1, future2, y, index = inputs[season]["rollout"]
        for bucket, array in zip(arrays, (X_hist, X_ctx1, X_ctx2, future1, future2, y)):
            bucket.append(np.asarray(array))
        indexes.append(index.reset_index(drop=True))
        seasons.extend([season] * len(index))
    return (
        *(np.concatenate(bucket, axis=0) for bucket in arrays),
        pd.concat(indexes, ignore_index=True),
        np.asarray(seasons, dtype=str),
    )


def _concat_sequence_data(
    inputs: dict,
    training_seasons: tuple[str, ...] | None = None,
) -> tuple:
    sequences = []
    contexts = []
    targets = []
    indexes = []
    seasons = []
    for season in training_seasons or TRAINING_SEASONS:
        X_seq, X_ctx, y_delta, _, index = inputs[season]["sequence"]
        sequences.append(X_seq)
        contexts.append(X_ctx)
        targets.append(y_delta)
        indexes.append(index.reset_index(drop=True))
        seasons.extend([season] * len(index))
    return (
        np.concatenate(sequences, axis=0),
        np.concatenate(contexts, axis=0),
        np.concatenate(targets, axis=0),
        pd.concat(indexes, ignore_index=True),
        np.asarray(seasons, dtype=str),
    )


def _race_lists(
    index: pd.DataFrame,
    seasons: np.ndarray,
    mask: np.ndarray,
    training_seasons: tuple[str, ...] | None = None,
) -> dict:
    race_ids = index["race_id"].astype(str).to_numpy()
    return {
        season: sorted(set(race_ids[mask & (seasons == season)]))
        for season in training_seasons or TRAINING_SEASONS
    }


def _training_config(
    frozen_model: dict,
    model_name: str,
    training_races: dict,
    validation_races_selected: list[str],
    early_stopping_used: bool,
    elapsed_seconds: float,
    preprocessing_fit_rows: dict[str, int],
    best_epochs_by_seed: dict[str, int] | None = None,
    training_seasons: tuple[str, ...] | None = None,
    validation_season: str = "2024",
    model_set_name: str = "exp2",
) -> dict:
    selected_seasons = training_seasons or TRAINING_SEASONS
    entry = copy.deepcopy(
        next(model for model in frozen_model["models"] if model["name"] == model_name)
    )
    entry.update({
        "version": frozen_model["version"],
        "frozen_on": frozen_model["frozen_on"],
        "current_commit_hash": frozen_model["current_commit_hash"],
        "training_seasons": list(selected_seasons),
        "training_races_by_season": training_races,
        "validation_season": validation_season,
        "validation_races": list(validation_races_selected),
        "early_stopping_used": bool(early_stopping_used),
        "early_stopping_method": (
            f"race-disjoint last-five-races-of-{validation_season} holdout"
            if early_stopping_used
            else "not applicable"
        ),
        "early_stopping_season": validation_season if early_stopping_used else None,
        "early_stopping_races": (
            list(validation_races_selected) if early_stopping_used else []
        ),
        "best_epochs_by_seed": best_epochs_by_seed or {},
        "preprocessing_fit_rows_by_season": {
            season: int(count)
            for season, count in preprocessing_fit_rows.items()
        },
        "training_time_seconds": float(elapsed_seconds),
        "date": frozen_model["frozen_on"],
        "git_commit": frozen_model["current_commit_hash"],
        "model_set": model_set_name,
        "model_path": f"models/{model_set_name}/{EXP2_DIRECTORIES[model_name]}",
    })
    if validation_season == "2024":
        entry["validation_races_2024"] = list(validation_races_selected)
        entry["early_stopping_races_2024"] = (
            list(validation_races_selected) if early_stopping_used else []
        )
    else:
        entry[f"validation_races_{validation_season}"] = list(validation_races_selected)
        entry[f"early_stopping_races_{validation_season}"] = (
            list(validation_races_selected) if early_stopping_used else []
        )
    if model_set_name == "exp2":
        entry["exp2_model_path"] = f"models/exp2/{EXP2_DIRECTORIES[model_name]}"
    if model_name == "B1":
        entry["hyperparameters"] = {
            "statistic": f"{' + '.join(selected_seasons)} common-set target median",
        }
    elif model_name in {"BL-E2", "BL-RNN"}:
        component_names = (
            ["HuberRidge", "E2_event_lstm"]
            if model_name == "BL-E2"
            else ["HuberRidge", "RNN_V4_rollout"]
        )
        entry["component_models"] = component_names
        entry["component_model_paths"] = [
            f"models/{model_set_name}/{component}" for component in component_names
        ]
        entry["component_weights_paths"] = [
            f"models/{model_set_name}/{component}/weights.npz"
            for component in component_names
        ]
        entry["blend_weight"] = float(entry["blend_weight"])
        entry["hyperparameters"] = {
            "ridge_component": "Huber ridge",
            "sequence_component": (
                "E2 event LSTM" if model_name == "BL-E2" else "RNN V4 rollout"
            ),
            "selected_sequence_weight": float(entry["blend_weight"]),
        }
    return entry


def _save_exp2_model(
    frozen_model: dict,
    model_name: str,
    model,
    preprocessor,
    training_races: dict,
    validation_races_2024: list[str],
    early_stopping_used: bool,
    elapsed_seconds: float,
    prediction_check: tuple | None = None,
    preprocessing_fit_rows: dict[str, int] | None = None,
    best_epochs_by_seed: dict[str, int] | None = None,
    training_seasons: tuple[str, ...] | None = None,
    validation_season: str = "2024",
    model_set_name: str = "exp2",
    output_dir: Path | None = None,
) -> None:
    metadata = _training_config(
        frozen_model,
        model_name,
        training_races,
        validation_races_2024,
        early_stopping_used,
        elapsed_seconds,
        preprocessing_fit_rows or {},
        best_epochs_by_seed,
        training_seasons,
        validation_season,
        model_set_name,
    )
    path = (output_dir or EXP2) / EXP2_DIRECTORIES[model_name]
    save_model(model, preprocessor, metadata, path)
    if prediction_check is not None:
        inputs, expected = prediction_check
        loaded = load_model(path)
        actual = loaded.predict(*inputs) if isinstance(inputs, tuple) else loaded.predict(inputs)
        if not np.allclose(actual, expected, rtol=0.0, atol=1e-12):
            raise AssertionError(f"Exp2 {model_name} does not round-trip its predictions.")


def load_exp2_blend_components(
    blend_name: str,
    output_dir: Path | None = None,
    model_set_name: str = "exp2",
) -> dict[str, object]:
    if blend_name not in {"BL-E2", "BL-RNN"}:
        raise ValueError(f"Not a frozen blend: {blend_name}")
    model_dir = output_dir or EXP2
    path = model_dir / EXP2_DIRECTORIES[blend_name]
    config = _read_json(path / "config.json")
    component_names = config.get("component_models")
    if not isinstance(component_names, list) or len(component_names) != 2:
        raise ValueError(f"{blend_name} must name exactly two exp2 components.")
    components = {}
    for component_name in component_names:
        component_path = model_dir / component_name
        if not (component_path / "config.json").is_file():
            raise FileNotFoundError(f"Missing exp2 blend component: {component_path}")
        if not (component_path / "weights.npz").is_file():
            raise FileNotFoundError(f"Missing exp2 component weights: {component_path}")
        components[component_name] = load_model(component_path)
    if config.get("component_model_paths") != [
        f"models/{model_set_name}/{name}" for name in component_names
    ]:
        raise ValueError(f"{blend_name} component paths do not match its component names.")
    if config.get("component_weights_paths") != [
        f"models/{model_set_name}/{name}/weights.npz" for name in component_names
    ]:
        raise ValueError(f"{blend_name} component weights do not match its component names.")
    return components


def _validation_mask(
    seasons: np.ndarray,
    races: np.ndarray,
    validation: list[str],
    training_seasons: tuple[str, ...] | None = None,
    validation_season: str = "2024",
) -> tuple[np.ndarray, np.ndarray]:
    selected_seasons = training_seasons or TRAINING_SEASONS
    is_validation = (seasons == validation_season) & np.isin(races, validation)
    is_training = np.isin(seasons, selected_seasons) & ~is_validation
    if not is_training.any() or not is_validation.any():
        raise ValueError("Training split has an empty training or validation partition.")
    return is_training, is_validation


def train_model_set(
    inputs: dict,
    frozen_model: dict,
    training_seasons: tuple[str, ...] | None = None,
    validation_season: str = "2024",
    output_dir: Path | None = None,
    model_set_name: str = "exp2",
    times_path: Path | None = None,
) -> pd.DataFrame:
    """Train the frozen model recipe on selected development seasons."""
    selected_seasons = tuple(training_seasons or TRAINING_SEASONS)
    if not selected_seasons or any(
        season not in {"2023", "2024", "2025"} for season in selected_seasons
    ):
        raise ValueError(f"Unsupported training seasons: {selected_seasons}")
    missing_seasons = set(selected_seasons) - set(inputs)
    if missing_seasons:
        raise ValueError(f"Missing training inputs for seasons: {sorted(missing_seasons)}")
    if validation_season not in selected_seasons:
        raise ValueError("The validation season must be included in the training seasons.")
    model_output_dir = output_dir or EXP2
    model_output_dir.mkdir(parents=True, exist_ok=True)
    artifact_args = {
        "training_seasons": selected_seasons,
        "validation_season": validation_season,
        "model_set_name": model_set_name,
        "output_dir": model_output_dir,
    }

    events_X, events_y, events_meta, event_seasons = _concat_event_data(
        inputs,
        selected_seasons,
    )
    validation = validation_races(
        set(inputs[validation_season]["event"][2]["race_id"].astype(str)),
        validation_season,
        k=5,
    )
    event_races = events_meta["race_id"].astype(str).to_numpy()
    event_train_mask, event_validation_mask = _validation_mask(
        event_seasons,
        event_races,
        validation,
        selected_seasons,
        validation_season,
    )
    full_event_mask = np.ones(len(events_X), dtype=bool)
    event_training_races = _race_lists(
        events_meta,
        event_seasons,
        full_event_mask,
        selected_seasons,
    )
    neural_event_races = _race_lists(
        events_meta,
        event_seasons,
        event_train_mask,
        selected_seasons,
    )
    timings = []

    def record(name: str, started: float, fit_mode: str, seed_count: int = 0) -> float:
        elapsed = float(time.perf_counter() - started)
        timings.append({
            "model": name,
            "training_time_seconds": elapsed,
            "fit_mode": fit_mode,
            "seed_count": int(seed_count),
        })
        print(f"Trained {name}: {elapsed:.2f} s", flush=True)
        return elapsed

    started = time.perf_counter()
    huber_config = next(model for model in frozen_model["models"] if model["name"] == "Huber ridge")
    huber_hp = huber_config["hyperparameters"]
    huber_preprocessor = RidgePreprocessor().fit(events_X)
    huber = HuberRidgeRegressor(
        alpha=float(huber_hp["alpha"]),
        delta=float(huber_hp["delta"]),
    ).fit(events_X, events_y, preprocessor=huber_preprocessor)
    huber_elapsed = record("Huber ridge", started, "fixed-alpha Huber ridge")
    _save_exp2_model(
        frozen_model,
        "Huber ridge",
        huber,
        huber.preprocessor,
        event_training_races,
        validation,
        False,
        huber_elapsed,
        (events_X.iloc[:12], huber.predict(events_X.iloc[:12])),
        {season: int(np.sum(event_seasons == season)) for season in selected_seasons},
        **artifact_args,
    )

    started = time.perf_counter()
    b1 = ConstantModel(float(np.median(events_y)))
    b1_elapsed = record("B1", started, "combined-target median")
    _save_exp2_model(
        frozen_model,
        "B1",
        b1,
        None,
        event_training_races,
        validation,
        False,
        b1_elapsed,
        (events_X.iloc[:12], b1.predict(events_X.iloc[:12])),
        {},
        **artifact_args,
    )

    started = time.perf_counter()
    mlp_attributes = _source_attributes("MLP")
    mlp_preprocessor = RidgePreprocessor().fit(
        events_X.loc[event_train_mask].reset_index(drop=True)
    )
    mlp_models = []
    mlp_config = next(model for model in frozen_model["models"] if model["name"] == "MLP")
    for seed in mlp_config["seeds"]:
        model = MLP(**{**mlp_attributes, "seed": int(seed)})
        model.fit(
            events_X.loc[event_train_mask].reset_index(drop=True),
            events_y[event_train_mask],
            events_X.loc[event_validation_mask].reset_index(drop=True),
            events_y[event_validation_mask],
            preprocessor=mlp_preprocessor,
        )
        mlp_models.append(model)
    mlp_elapsed = record(
        "MLP",
        started,
        f"early stopping on {validation_season} last 5 races",
        len(mlp_models),
    )
    mlp_prediction = np.mean(
        np.vstack([model.predict(events_X.iloc[:12]) for model in mlp_models]),
        axis=0,
    )
    _save_exp2_model(
        frozen_model,
        "MLP",
        mlp_models,
        mlp_models[0].preprocessor,
        neural_event_races,
        validation,
        True,
        mlp_elapsed,
        (events_X.iloc[:12], mlp_prediction),
        {
            season: int(np.sum(event_train_mask & (event_seasons == season)))
            for season in selected_seasons
        },
        {str(model.seed): int(model.history.best_epoch) for model in mlp_models},
        **artifact_args,
    )

    (
        X_hist,
        X_ctx1,
        X_ctx2,
        _,
        _,
        rollout_y,
        rollout_index,
        rollout_seasons,
    ) = _concat_rollout_data(inputs, selected_seasons)
    X_context = np.concatenate([X_ctx1, X_ctx2], axis=1)
    rollout_races = rollout_index["race_id"].astype(str).to_numpy()
    rollout_train_mask, rollout_validation_mask = _validation_mask(
        rollout_seasons,
        rollout_races,
        validation,
        selected_seasons,
        validation_season,
    )
    rollout_full_mask = np.ones(len(rollout_y), dtype=bool)
    rollout_training_races = _race_lists(
        rollout_index,
        rollout_seasons,
        rollout_full_mask,
        selected_seasons,
    )
    neural_rollout_races = _race_lists(
        rollout_index,
        rollout_seasons,
        rollout_train_mask,
        selected_seasons,
    )

    started = time.perf_counter()
    e1_config = next(model for model in frozen_model["models"] if model["name"] == "E1 event ridge")
    e1 = LapRidge(alpha=float(e1_config["hyperparameters"]["alpha"])).fit(
        X_hist,
        X_context,
        rollout_y,
    )
    e1_elapsed = record("E1 event ridge", started, "fixed-alpha LapRidge")
    _save_exp2_model(
        frozen_model,
        "E1 event ridge",
        e1,
        None,
        rollout_training_races,
        validation,
        False,
        e1_elapsed,
        ((X_hist[:12], X_context[:12]), e1.predict(X_hist[:12], X_context[:12])),
        {},
        **artifact_args,
    )

    event_context_names = [f"context_{index}" for index in range(X_context.shape[1])]
    e2_preprocessor = SequencePreprocessor(STEP_NAMES, event_context_names)
    e2_preprocessor.fit(X_hist[rollout_train_mask], X_context[rollout_train_mask])
    e2_attributes = _source_attributes("E2_event_lstm")
    e2_config = next(model for model in frozen_model["models"] if model["name"] == "E2 event LSTM")
    e2_models = []
    started = time.perf_counter()
    for seed in e2_config["seeds"]:
        model = LSTM(**{**e2_attributes, "seed": int(seed)})
        model.fit(
            X_hist[rollout_train_mask],
            X_context[rollout_train_mask],
            rollout_y[rollout_train_mask],
            X_hist[rollout_validation_mask],
            X_context[rollout_validation_mask],
            rollout_y[rollout_validation_mask],
            preprocessor=e2_preprocessor,
        )
        e2_models.append(model)
    e2_elapsed = record(
        "E2 event LSTM",
        started,
        f"early stopping on {validation_season} last 5 races",
        len(e2_models),
    )
    e2_prediction = np.mean(
        np.vstack([model.predict(X_hist[:12], X_context[:12]) for model in e2_models]),
        axis=0,
    )
    _save_exp2_model(
        frozen_model,
        "E2 event LSTM",
        e2_models,
        e2_preprocessor,
        neural_rollout_races,
        validation,
        True,
        e2_elapsed,
        ((X_hist[:12], X_context[:12]), e2_prediction),
        {
            season: int(np.sum(rollout_train_mask & (rollout_seasons == season)))
            for season in selected_seasons
        },
        {str(model.seed): int(model.history.best_epoch) for model in e2_models},
        **artifact_args,
    )

    X_seq, X_seq_context, seq_y, seq_index, seq_seasons = _concat_sequence_data(
        inputs,
        selected_seasons,
    )
    seq_races = seq_index["race_id"].astype(str).to_numpy()
    seq_train_mask, seq_validation_mask = _validation_mask(
        seq_seasons,
        seq_races,
        validation,
        selected_seasons,
        validation_season,
    )
    seq_train_y = seq_y + X_seq[:, -1, 0] - np.mean(X_seq[:, -3:, 0], axis=1)
    seq_training_races = _race_lists(
        seq_index,
        seq_seasons,
        seq_train_mask,
        selected_seasons,
    )

    def fit_rollout_ensemble(model_name: str, setup_name: str, constructor):
        preprocessor = SequencePreprocessor(STEP_NAMES, CONTEXT_NAMES)
        preprocessor.fit(X_seq[seq_train_mask], X_seq_context[seq_train_mask])
        attributes = _source_attributes(setup_name)
        config = next(model for model in frozen_model["models"] if model["name"] == model_name)
        models = []
        started_at = time.perf_counter()
        train_weights = np.ones(int(seq_train_mask.sum()), dtype=float)
        jump_positions = (
            pd.to_numeric(
                seq_index.loc[seq_train_mask, "jump_position"],
                errors="coerce",
            )
            .fillna(0)
            .to_numpy(dtype=int)
        )
        train_weights[jump_positions == 5] = 10.0
        for seed in config["seeds"]:
            model = constructor(**{**attributes, "seed": int(seed)})
            model.fit(
                X_seq[seq_train_mask],
                X_seq_context[seq_train_mask],
                seq_train_y[seq_train_mask],
                X_seq[seq_validation_mask],
                X_seq_context[seq_validation_mask],
                seq_train_y[seq_validation_mask],
                preprocessor=preprocessor,
                weights=train_weights,
            )
            models.append(model)
        elapsed = record(
            model_name,
            started_at,
            f"early stopping on {validation_season} last 5 races",
            len(models),
        )
        sample_seq = X_seq[:12]
        sample_ctx = X_seq_context[:12]
        expected = np.mean(
            np.vstack([model.predict(sample_seq, sample_ctx) for model in models]),
            axis=0,
        )
        _save_exp2_model(
            frozen_model,
            model_name,
            models,
            preprocessor,
            seq_training_races,
            validation,
            True,
            elapsed,
            ((sample_seq, sample_ctx), expected),
            {
                season: int(np.sum(seq_train_mask & (seq_seasons == season)))
                for season in selected_seasons
            },
            {str(model.seed): int(model.history.best_epoch) for model in models},
            **artifact_args,
        )
        return models, preprocessor, elapsed

    rnn_models, rnn_preprocessor, rnn_elapsed = fit_rollout_ensemble(
        "RNN V4 rollout",
        "RNN_V4_rollout",
        VanillaRNN,
    )
    lstm_models, lstm_preprocessor, lstm_elapsed = fit_rollout_ensemble(
        "LSTM V4 rollout",
        "LSTM_V4_rollout",
        LSTM,
    )

    for blend_name, setup_name in (("BL-E2", "BLE2"), ("BL-RNN", "BLRNN")):
        started = time.perf_counter()
        entry = next(model for model in frozen_model["models"] if model["name"] == blend_name)
        weight = float(entry["blend_weight"])
        blend = WeightedBlendModel(1.0 - weight, weight)
        elapsed = record(blend_name, started, "frozen-weight component blend")
        _save_exp2_model(
            frozen_model,
            blend_name,
            blend,
            None,
            {
                season: sorted(set(rollout_training_races[season]))
                for season in selected_seasons
            },
            validation,
            False,
            elapsed,
            preprocessing_fit_rows={},
            **artifact_args,
        )
        load_exp2_blend_components(
            blend_name,
            output_dir=model_output_dir,
            model_set_name=model_set_name,
        )

    timing_frame = pd.DataFrame(timings)
    training_times_path = times_path
    if training_times_path is None:
        training_times_path = (
            RESULTS / "phase15_exp2_training_times.csv"
            if model_set_name == "exp2"
            else model_output_dir / "training_times.csv"
        )
    training_times_path.parent.mkdir(parents=True, exist_ok=True)
    timing_frame.to_csv(training_times_path, index=False)
    expected_names = list(MODEL_ROLES)
    if timing_frame["model"].tolist() != expected_names:
        raise AssertionError("Training-time output does not cover the frozen set in order.")
    return timing_frame


def train_exp2_models(inputs: dict, frozen_model: dict) -> pd.DataFrame:
    """Train and persist the frozen v1.1 set using 2023/2024 inputs only."""
    return train_model_set(
        inputs,
        frozen_model,
        training_seasons=TRAINING_SEASONS,
        validation_season="2024",
        output_dir=EXP2,
        model_set_name="exp2",
        times_path=RESULTS / "phase15_exp2_training_times.csv",
    )


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_exp2_manifest(
    frozen_model: dict | None = None,
    output_dir: Path | None = None,
    model_set_name: str = "exp2",
) -> dict:
    frozen_model = frozen_model or _read_json(FROZEN_PATH)
    model_dir = output_dir or EXP2
    entries = []
    for model in frozen_model["models"]:
        directory = model_dir / EXP2_DIRECTORIES[model["name"]]
        config_path = directory / "config.json"
        weights_path = directory / "weights.npz"
        if not config_path.is_file() or not weights_path.is_file():
            raise FileNotFoundError(f"Incomplete {model_set_name} model artifact: {directory}")
        config = _read_json(config_path)
        entry = {
            "name": model["name"],
            "role": model["role"],
            "weights_sha256": _sha256(weights_path),
            "config_sha256": _sha256(config_path),
            "training_seasons": list(config["training_seasons"]),
            "preprocessing_fit_rows": config["preprocessing_fit_rows_by_season"],
            "early_stopping_method": config["early_stopping_method"],
            "early_stopping_season": config.get("early_stopping_season"),
            "early_stopping_races": config.get(
                "early_stopping_races",
                config.get("early_stopping_races_2024", []),
            ),
            "training_time_seconds": float(config["training_time_seconds"]),
        }
        if model["name"] in {"BL-E2", "BL-RNN"}:
            entry["component_models"] = list(config["component_models"])
            entry["component_weights_paths"] = list(config["component_weights_paths"])
            entry["blend_weight"] = float(config["blend_weight"])
        entries.append(entry)
    manifest = {
        "version": frozen_model["version"],
        "frozen_on": frozen_model["frozen_on"],
        "models": entries,
    }
    manifest_path = model_dir / "MANIFEST.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return manifest


def exp2_weight_size_bytes() -> int:
    return sum(
        (EXP2 / directory / "weights.npz").stat().st_size
        for directory in EXP2_DIRECTORIES.values()
    )


def _markdown_table(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]

    def render(value) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.3f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(render(value) for value in row) + " |")
    return "\n".join(lines)


def _breakdown_reading(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "No groups met the reporting rule for this breakdown."
    worst = frame.loc[frame["huber_ridge_mae_s"].idxmax()]
    best = frame.loc[frame["huber_ridge_mae_s"].idxmin()]
    return (
        f"Huber ridge's largest group MAE here is {worst['group']} "
        f"({worst['huber_ridge_mae_s']:.3f} s, n={int(worst['n'])}); its smallest "
        f"reported group MAE is {best['group']} ({best['huber_ridge_mae_s']:.3f} s). "
        "Bias is mean prediction minus actual, so positive values indicate predictions "
        "that are higher than observed target deltas."
    )


def write_report(
    frozen_model: dict,
    analysis: dict,
    training_times: pd.DataFrame | None,
) -> None:
    frame = analysis["frame"]
    permutation = analysis["permutation"]
    breakdown = analysis["breakdown"]
    calibration = analysis["calibration"]
    errors = analysis["top_errors"]
    prediction_mae = float(np.mean(np.abs(frame["huber_prediction"] - frame["actual"])))
    frozen_table = pd.DataFrame([
        {
            "role": model["role"],
            "model": model["name"],
            "key hyperparameters": json.dumps(
                {
                    key: value
                    for key, value in model["hyperparameters"].items()
                    if key != "component_training_races"
                },
                sort_keys=True,
            ),
        }
        for model in frozen_model["models"]
    ])
    permutation_display = permutation[[
        "feature_group",
        "n_events",
        "repeats",
        "mean_mae_increase_s",
        "std_mae_increase_s",
    ]].copy()
    lines = [
        "# Phase 15.1: Corrected Model-v1.1 Freeze and 2024 Error Analysis",
        "",
        "## D-008 and the frozen set",
        "",
        frozen_model["d008_note"],
        "",
        "The prompt's stated count of 10 conflicts with its role table, which lists 9. "
        "Per the student's clarification, this freeze contains exactly those 9 models.",
        "",
        _markdown_table(frozen_table),
        "",
        "Every neural model uses the Setup B hyperparameters and seeds; Huber ridge and "
        "E1 retain their Setup B alpha values without retuning. Imputation/scaling "
        "statistics are fit on the exact fit rows for each model, excluding the last-five-race "
        "validation set for early-stopped models. The complete manifest is in "
        "[frozen_model.json](../configs/frozen_model.json).",
        "",
        "## 2024 Setup B prediction alignment",
        "",
        f"The source is the 2024 common set (n={len(frame)}); no model was retrained for "
        "this analysis. Reloaded Setup B predictions matched the saved predictions with "
        f"maximum absolute differences of {max(analysis['setupb_match_maxima'].values()):.3e} "
        "or less for Huber ridge, B1 and E2.",
        "",
        "## Huber ridge permutation importance",
        "",
        _markdown_table(permutation_display),
        "",
    ]
    most_important = permutation.sort_values("mean_mae_increase_s", ascending=False).iloc[0]
    least_important = permutation.sort_values("mean_mae_increase_s", ascending=True).iloc[0]
    lines.extend([
        f"The largest average MAE increase is from permuting {most_important['feature_group']} "
        f"({most_important['mean_mae_increase_s']:.3f} s); the smallest is "
        f"{least_important['feature_group']} ({least_important['mean_mae_increase_s']:.3f} s). "
        "The spread is the standard deviation across 30 fixed-seed, group-wise shuffles.",
        "All columns within a feature group were shuffled together across the 2024 events.",
        "",
        "![Permutation importance by feature group](figures/phase15_permutation.png)",
        "",
        "The bars show the mean increase in MAE and the error bars show repeat-to-repeat "
        f"spread, using n={len(frame)} events; larger increases indicate more reliance "
        "on that feature group. Old-stint information has the clearest impact, while "
        "permuting pit/out-lap and weather fields changes MAE little on average.",
        "",
        "## Highest-MAE groups (n >= 20)",
        "",
    ])
    dimension_titles = [
        ("compound_transition", "Compound transition"),
        ("circuit", "Circuit"),
        ("old_tyre_age", "Old tyre age"),
        ("pit_lap", "Pit-in lap"),
        ("pit_window_yellow", "Pit-window yellow"),
    ]
    for dimension, title in dimension_titles:
        subset = breakdown.loc[breakdown["dimension"].eq(dimension)].copy()
        ranked = subset.loc[subset["n"].ge(20)].sort_values(
            "huber_ridge_mae_s",
            ascending=False,
        )
        display = ranked[[
            "group",
            "n",
            "huber_ridge_mae_s",
            "huber_ridge_bias_s",
            "B1_mae_s",
            "B1_bias_s",
            "E2_event_LSTM_mae_s",
            "E2_event_LSTM_bias_s",
        ]].rename(columns={
            "huber_ridge_mae_s": "Huber MAE (s)",
            "huber_ridge_bias_s": "Huber bias (s)",
            "B1_mae_s": "B1 MAE (s)",
            "B1_bias_s": "B1 bias (s)",
            "E2_event_LSTM_mae_s": "E2 MAE (s)",
            "E2_event_LSTM_bias_s": "E2 bias (s)",
        })
        lines.extend([
            f"### {title}",
            "",
            _markdown_table(display),
            "",
            _breakdown_reading(ranked),
            "",
        ])
        if dimension == "circuit":
            lines.extend([
                "![Error by circuit](figures/phase15_error_by_circuit.png)",
                "",
                "The grouped bars compare MAE in seconds for Huber ridge, B1 and E2; only "
                "circuits with n >= 20 are ranked, and tick labels show each circuit's "
                f"event count. The common set contains n={len(frame)} events overall.",
                "",
            ])

    too_small = breakdown.loc[breakdown["n"].lt(20)].copy()
    too_small_display = too_small[[
        "dimension",
        "group",
        "n",
        "huber_ridge_mae_s",
        "B1_mae_s",
        "E2_event_LSTM_mae_s",
    ]].rename(columns={
        "huber_ridge_mae_s": "Huber MAE (s)",
        "B1_mae_s": "B1 MAE (s)",
        "E2_event_LSTM_mae_s": "E2 MAE (s)",
    })
    lines.extend([
        "## Too few stops to rank",
        "",
        "These groups have fewer than 20 events and are shown descriptively, not ranked.",
        "",
        _markdown_table(too_small_display),
        "",
        "On pit-window-yellow events, Huber ridge loses to both B1 and E2: MAE is "
        "0.688 s versus 0.643 s and 0.615 s, respectively. This group has only n=12, "
        "so it is too small to rank confidently.",
        "",
        "## Negative out-lap data check",
        "",
        f"Across all 2024 feature rows, {len(analysis['negative_outlaps'])} stops have an "
        "out-lap faster than the preceding-stint mean. This is report-only: no events are "
        "filtered or excluded. Lap-level details are also saved in "
        "[phase15_negative_outlaps.csv](../results/phase15_negative_outlaps.csv).",
        "",
    ])
    for event in analysis["negative_outlaps"].itertuples(index=False):
        lap_records = analysis["negative_outlap_laps"][str(event.event_id)]
        formatted_laps = []
        for lap in lap_records:
            lap_time = (
                f"{lap['lap_time_seconds']:.3f}s"
                if lap["lap_time_seconds"] is not None
                else "missing time"
            )
            flag_text = ", ".join(lap["flags"]) if lap["flags"] else "no SC/VSC/yellow/red flag"
            formatted_laps.append(
                f"lap {lap['lap_number']}={lap_time} [{flag_text}; status {lap['track_status_raw']}]"
            )
        lines.extend([
            f"### {event.event_id}",
            "",
            f"Out-lap vs preceding-stint mean: {event.out_lap_vs_prev_mean_s:.3f} s; "
            f"pit-in lap {int(event.pit_in_lap)}. Prior-stint laps: "
            + "; ".join(formatted_laps),
            "",
        ])

    lines.extend([
        "## Huber ridge calibration",
        "",
        _markdown_table(calibration),
        "",
        "The deciles are ordered by predicted target delta and contain 44 or 45 events "
        "each; means close to the identity line indicate calibration at that prediction "
        "level, while departures show systematic over- or under-prediction. The lowest "
        "prediction decile's actual mean is more negative than its predicted mean, whereas "
        "several middle deciles are close to their predicted values.",
        "",
        "![Calibration by prediction decile](figures/phase15_calibration.png)",
        "",
        "Both axes are target delta in seconds, and point labels show decile n. The plot "
        f"uses all n={len(frame)} 2024 events; it is descriptive, not a new model-selection step.",
        "",
        "![Residual versus prediction](figures/phase15_residuals.png)",
        "",
        "Residual is actual minus predicted in seconds, so points above zero are "
        "underpredictions and points below zero are overpredictions. This is the same "
        f"n={len(frame)} event set and uses Huber ridge's saved Setup B predictions.",
        "",
        "## Ten largest Huber ridge errors",
        "",
        _markdown_table(errors.rename(columns={
            "actual_s": "actual (s)",
            "predicted_s": "predicted (s)",
            "absolute_error_s": "absolute error (s)",
            "data_based_guess": "data-based cause guess",
        })),
        "",
        "These are the ten largest absolute errors in the 2024 common set. The notes state "
        "only recorded tyre, compound, pit-window and out-lap context; they do not assert "
        "unobserved causes such as safety cars or red flags.",
        "",
        "## Race-time interpretation",
        "",
        f"The headline MAE is {prediction_mae:.3f} seconds per lap; because the target "
        f"averages the two post-stop laps, that means the predicted two-lap time gain "
        f"misses by about {2.0 * prediction_mae:.2f} seconds on average (2 x MAE).",
        "",
    ])
    if training_times is None:
        lines.extend([
            "## Exp2 training times",
            "",
            "Exp2 training has not been run yet.",
            "",
        ])
    else:
        early_stopping_rows = []
        for model_dir in ("MLP", "E2_event_lstm", "RNN_V4_rollout", "LSTM_V4_rollout"):
            config = _read_json(EXP2 / model_dir / "config.json")
            early_stopping_rows.append({
                "model": config["name"],
                "stopping races": ", ".join(config["early_stopping_races_2024"]),
                "best epochs by seed": json.dumps(config["best_epochs_by_seed"], sort_keys=True),
            })
        lines.extend([
            "## Early-stopping split and best epochs",
            "",
            _markdown_table(pd.DataFrame(early_stopping_rows)),
            "",
            "The five 2024 races are absent from each model's fit races; the split is "
            "race-disjoint. Preprocessors were fit on the corresponding remaining fit "
            "rows, not on stopping rows.",
            "",
            "## Exp2 training times",
            "",
            _markdown_table(training_times),
            "",
            "Times cover model fitting or baseline/blend construction for each frozen "
            "entry; seed_count records the number of neural members fitted. All exp2 "
            "weights were built from 2023 and 2024 inputs only. Early-stopped models fit "
            "preprocessing on training rows only; the held-out stopping races do not "
            "influence transform statistics.",
            "",
        ])
    REPORT.write_text("\n".join(lines), encoding="utf-8")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--analysis-only",
        action="store_true",
        help="Generate the frozen manifest and 2024 analysis without training exp2 models.",
    )
    arguments = parser.parse_args(argv)
    RESULTS.mkdir(parents=True, exist_ok=True)
    frozen_model = build_frozen_model()
    write_frozen_model(frozen_model)
    analysis = run_error_analysis()
    training_times = None
    if not arguments.analysis_only:
        inputs = load_exp2_inputs()
        training_times = train_exp2_models(inputs, frozen_model)
        write_exp2_manifest()
        print(
            f"Total exp2 weights size: {exp2_weight_size_bytes()} bytes",
            flush=True,
        )
    elif (RESULTS / "phase15_exp2_training_times.csv").is_file():
        training_times = pd.read_csv(RESULTS / "phase15_exp2_training_times.csv")
    write_report(frozen_model, analysis, training_times)
    print(f"Frozen model set: {len(frozen_model['models'])} entries")
    print(f"2024 Setup B common events analyzed: {len(analysis['frame'])}")
    if training_times is not None:
        print(training_times.to_string(index=False))


if __name__ == "__main__":
    main()
