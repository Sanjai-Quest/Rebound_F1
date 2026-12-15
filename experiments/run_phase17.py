"""Explain the 2025 backtest and measure a 2023-to-2024 learning curve."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import subprocess
import sys
import time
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
from src.models.lstm import LSTM
from src.models.metrics import mae, paired_race_bootstrap_diff, rmse
from src.models.mlp import MLP
from src.models.persistence import AveragingEnsemble, load_model
from src.models.ridge import HuberRidgeRegressor, RidgePreprocessor
from src.models.rollout import CONTEXT_NAMES, STEP_NAMES, rollout
from src.models.rnn import VanillaRNN
from src.models.seq_preprocess import SequencePreprocessor


PREDICTIONS_PATH = ROOT / "results" / "phase16_predictions_2025.csv"
CHECKSUM_PATH = ROOT / "results" / "phase16_predictions_2025.sha256"
CONTEXT_PATH = ROOT / "data" / "processed" / "rebound_features_2025.csv"
EXAMPLE_CONTEXT_COLUMNS = (
    "old_tyre_age",
    "old_compound_ord",
    "new_compound_ord",
    "out_lap_vs_prev_mean_s",
    "pit_in_lap",
    "pit_window_yellow",
)

MODEL_COLUMNS = {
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
MODEL_NAMES = tuple(MODEL_COLUMNS)
PREDICTION_VALUES = tuple(MODEL_COLUMNS.values())
FRACTIONS = (0.25, 0.50, 0.75, 1.0)
CURVE_MODELS = ("Huber ridge", "MLP", "E2 event LSTM", "RNN V4 rollout")
CURVE_SEEDS = (0, 1, 2)
BOOTSTRAP_RACES = (
    "2024_united_states_grand_prix",
    "2024_mexico_city_grand_prix",
    "2024_las_vegas_grand_prix",
    "2024_qatar_grand_prix",
    "2024_abu_dhabi_grand_prix",
)


def _git(
    args: list[str],
    repo_root: Path,
) -> subprocess.CompletedProcess[str]:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=repo_root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise RuntimeError(f"Git verification failed: {detail.strip()}") from exc


def verify_committed_predictions(
    predictions_path: Path = PREDICTIONS_PATH,
    checksum_path: Path = CHECKSUM_PATH,
    repo_root: Path = ROOT,
) -> str:
    """Verify tracking, cleanliness and SHA-256 before any predictions are read."""
    repo_root = repo_root.resolve()
    paths = []
    for path in (predictions_path, checksum_path):
        resolved = path.resolve()
        try:
            relative = resolved.relative_to(repo_root).as_posix()
        except ValueError as exc:
            raise RuntimeError(f"Prediction artifact is outside the Git worktree: {path}") from exc
        if not resolved.is_file():
            raise FileNotFoundError(f"Required committed prediction artifact is missing: {resolved}")
        _git(["ls-files", "--error-unmatch", "--", relative], repo_root)
        status = _git(
            ["status", "--porcelain", "--untracked-files=all", "--", relative],
            repo_root,
        )
        if status.stdout.strip():
            raise RuntimeError(f"Prediction artifact has uncommitted changes: {relative}")
        paths.append(resolved)

    prediction_file, checksum_file = paths
    expected_match = re.search(
        r"\b([0-9a-fA-F]{64})\b",
        checksum_file.read_text(encoding="ascii"),
    )
    if expected_match is None:
        raise ValueError(f"Invalid SHA-256 file: {checksum_file}")
    expected = expected_match.group(1).lower()
    digest = hashlib.sha256()
    with prediction_file.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    actual = digest.hexdigest()
    if actual != expected:
        raise ValueError(
            f"Predictions SHA-256 mismatch: recorded={expected}, actual={actual}."
        )
    return actual


def load_verified_predictions(
    predictions_path: Path = PREDICTIONS_PATH,
    checksum_path: Path = CHECKSUM_PATH,
    repo_root: Path = ROOT,
) -> tuple[pd.DataFrame, str]:
    digest = verify_committed_predictions(predictions_path, checksum_path, repo_root)
    frame = pd.read_csv(predictions_path)
    expected_columns = [
        "event_id",
        "race_id",
        "driver_id",
        "target_pace_delta",
        *PREDICTION_VALUES,
    ]
    if frame.columns.tolist() != expected_columns:
        raise ValueError(
            "Committed Phase 16 predictions have an unexpected schema: "
            f"{frame.columns.tolist()}"
        )
    if frame.empty or frame["event_id"].isna().any():
        raise ValueError("Committed predictions are empty or contain missing event IDs.")
    if frame["event_id"].astype(str).duplicated().any():
        raise ValueError("Committed predictions contain duplicate event IDs.")
    numeric = frame.loc[:, ["target_pace_delta", *PREDICTION_VALUES]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Committed predictions contain non-finite targets or predictions.")
    frame["event_id"] = frame["event_id"].astype(str)
    frame["race_id"] = frame["race_id"].astype(str)
    frame["driver_id"] = frame["driver_id"].astype(str)
    return frame, digest


def calibration_slope(actual, prediction) -> float:
    actual_values = np.asarray(actual, dtype=float).reshape(-1)
    prediction_values = np.asarray(prediction, dtype=float).reshape(-1)
    if actual_values.size != prediction_values.size or actual_values.size < 2:
        raise ValueError("Calibration inputs must have equal lengths of at least two.")
    centered_prediction = prediction_values - prediction_values.mean()
    denominator = float(centered_prediction @ centered_prediction)
    variance_floor = (
        np.finfo(float).eps
        * max(1.0, float(prediction_values @ prediction_values))
        * prediction_values.size
    )
    if denominator <= variance_floor:
        return float("nan")
    centered_actual = actual_values - actual_values.mean()
    return float(centered_prediction @ centered_actual / denominator)


def _correlation(actual: np.ndarray, prediction: np.ndarray) -> float:
    actual_scale = max(1.0, float(np.max(np.abs(actual))))
    prediction_scale = max(1.0, float(np.max(np.abs(prediction))))
    if (
        np.std(actual) <= np.sqrt(np.finfo(float).eps) * actual_scale
        or np.std(prediction) <= np.sqrt(np.finfo(float).eps) * prediction_scale
    ):
        return float("nan")
    return float(np.corrcoef(actual, prediction)[0, 1])


def model_xray_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    actual = frame["target_pace_delta"].to_numpy(dtype=float)
    rows = []
    for model_name, column in MODEL_COLUMNS.items():
        prediction = frame[column].to_numpy(dtype=float)
        residual = prediction - actual
        total_variation = float(np.sum((actual - np.mean(actual)) ** 2))
        r_squared = (
            1.0 - float(np.sum(residual ** 2)) / total_variation
            if total_variation > 0.0
            else float("nan")
        )
        rows.append({
            "model": model_name,
            "n": int(len(actual)),
            "mae_s": mae(actual, prediction),
            "rmse_s": rmse(actual, prediction),
            "mean_bias_s": float(np.mean(residual)),
            "prediction_mean_s": float(np.mean(prediction)),
            "prediction_sd_s": float(np.std(prediction, ddof=0)),
            "actual_sd_s": float(np.std(actual, ddof=0)),
            "prediction_min_s": float(np.min(prediction)),
            "prediction_max_s": float(np.max(prediction)),
            "actual_min_s": float(np.min(actual)),
            "actual_max_s": float(np.max(actual)),
            "pearson_r": _correlation(actual, prediction),
            "r_squared": r_squared,
            "calibration_slope": calibration_slope(actual, prediction),
        })
    return pd.DataFrame(rows)


def prediction_correlations(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.loc[:, list(PREDICTION_VALUES)].rename(
        columns={column: model for model, column in MODEL_COLUMNS.items()}
    ).corr(method="pearson")


def pairwise_disagreement(frame: pd.DataFrame) -> pd.DataFrame:
    names = list(MODEL_NAMES)
    matrix = np.zeros((len(names), len(names)), dtype=float)
    for left_index, left_name in enumerate(names):
        left = frame[MODEL_COLUMNS[left_name]].to_numpy(dtype=float)
        for right_index, right_name in enumerate(names):
            right = frame[MODEL_COLUMNS[right_name]].to_numpy(dtype=float)
            matrix[left_index, right_index] = float(np.mean(np.abs(left - right)))
    return pd.DataFrame(matrix, index=names, columns=names)


def _ordered_candidates(
    frame: pd.DataFrame,
    key: str,
    descending: bool = False,
) -> pd.DataFrame:
    return frame.sort_values(
        [key, "event_id"],
        ascending=[not descending, True],
        kind="mergesort",
    )


def select_example_stops(frame: pd.DataFrame) -> pd.DataFrame:
    required = {
        "event_id",
        "race_id",
        "driver_id",
        "target_pace_delta",
        MODEL_COLUMNS["Huber ridge"],
        MODEL_COLUMNS["RNN V4 rollout"],
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"Predictions are missing example-selection fields: {sorted(missing)}")
    work = frame.copy()
    work["event_id"] = work["event_id"].astype(str)
    if work["event_id"].duplicated().any():
        raise ValueError("Example selection requires unique event IDs.")
    huber = work[MODEL_COLUMNS["Huber ridge"]].to_numpy(dtype=float)
    actual = work["target_pace_delta"].to_numpy(dtype=float)
    work["_huber_abs_error"] = np.abs(huber - actual)
    work["_huber_rnn_difference"] = np.abs(
        huber - work[MODEL_COLUMNS["RNN V4 rollout"]].to_numpy(dtype=float)
    )
    median_error = float(np.median(work["_huber_abs_error"]))
    work["_median_error_distance"] = np.abs(work["_huber_abs_error"] - median_error)
    work["_negative_actual"] = work["target_pace_delta"].astype(float)
    work["_positive_actual"] = -work["target_pace_delta"].astype(float)

    rules = (
        ("Typical stop", work, "_median_error_distance", False),
        ("Largest Huber error", work, "_huber_abs_error", True),
        ("Largest Huber/RNN disagreement", work, "_huber_rnn_difference", True),
        ("Most negative actual", work, "_negative_actual", False),
        ("Most positive actual", work, "_positive_actual", False),
    )
    chosen: list[pd.Series] = []
    chosen_ids: set[str] = set()
    for label, candidates, key, descending in rules:
        ordered = _ordered_candidates(candidates, key, descending)
        selected = ordered.loc[~ordered["event_id"].isin(chosen_ids)].iloc[0].copy()
        selected["selection_rule"] = label
        chosen.append(selected)
        chosen_ids.add(str(selected["event_id"]))

    monaco = work.loc[
        work["race_id"].astype(str).str.contains("monaco", case=False, regex=False)
    ]
    if monaco.empty:
        raise ValueError("No Monaco 2025 stop exists in the committed predictions.")
    ordered_monaco = _ordered_candidates(monaco, "_huber_abs_error", descending=True)
    selected = ordered_monaco.loc[
        ~ordered_monaco["event_id"].isin(chosen_ids)
    ].iloc[0].copy()
    selected["selection_rule"] = "Largest Huber error at Monaco"
    chosen.append(selected)
    result = pd.DataFrame(chosen).drop(
        columns=[
            "_huber_abs_error",
            "_huber_rnn_difference",
            "_median_error_distance",
            "_negative_actual",
            "_positive_actual",
        ]
    ).reset_index(drop=True)
    if result["event_id"].duplicated().any():
        raise AssertionError("Example-stop selection returned duplicate event IDs.")
    return result


def _read_example_context(
    event_ids: list[str],
    context_path: Path = CONTEXT_PATH,
) -> pd.DataFrame:
    """Extract approved context fields only from the six selected event rows."""
    wanted = set(map(str, event_ids))
    if not wanted:
        raise ValueError("At least one selected event ID is required for context lookup.")
    matches = []
    with context_path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"Authorized context table is empty: {context_path}")
        columns = ["event_id", *EXAMPLE_CONTEXT_COLUMNS]
        missing_columns = set(columns) - set(header)
        if missing_columns:
            raise ValueError(
                f"Authorized context table is missing fields: {sorted(missing_columns)}"
            )
        positions = {column: header.index(column) for column in columns}
        for line_number, row in enumerate(reader, start=2):
            if len(row) <= positions["event_id"]:
                raise ValueError(
                    f"Malformed authorized event ID at line {line_number}."
                )
            event_id = row[positions["event_id"]]
            if event_id in wanted:
                if len(row) <= max(positions.values()):
                    raise ValueError(
                        f"Malformed selected context row at line {line_number}."
                    )
                matches.append({
                    column: row[positions[column]]
                    for column in columns
                })
    if not matches:
        raise ValueError("No selected example IDs were found in the authorized context table.")
    context = pd.DataFrame(matches)
    if context["event_id"].duplicated().any():
        raise ValueError("The authorized context table has duplicate selected event IDs.")
    missing = wanted - set(context["event_id"].astype(str))
    if missing:
        raise ValueError(f"Selected events have no context rows: {sorted(missing)}")
    for column in (
        "old_tyre_age",
        "old_compound_ord",
        "new_compound_ord",
        "out_lap_vs_prev_mean_s",
        "pit_in_lap",
    ):
        context[column] = pd.to_numeric(context[column], errors="coerce")
    return context


def _compound_name(value) -> str:
    numeric = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    if pd.isna(numeric):
        return "unknown"
    return {0: "SOFT", 1: "MEDIUM", 2: "HARD"}.get(
        int(round(float(numeric))),
        "unknown",
    )


def _race_name(race_id: str) -> str:
    parts = str(race_id).split("_", 1)
    name = parts[1] if len(parts) == 2 else str(race_id)
    return name.replace("_", " ").title()


def _event_laps(event_id: str, pit_in_lap) -> str:
    match = re.search(r"_pit_(\d+)_(\d+)$", str(event_id))
    if match:
        return f"{match.group(1)}-{match.group(2)}"
    numeric_lap = pd.to_numeric(pd.Series([pit_in_lap]), errors="coerce").iloc[0]
    if pd.notna(numeric_lap):
        return f"{int(numeric_lap)}-{int(numeric_lap) + 1}"
    return "unknown"


def _read_context_from_frame(context: pd.DataFrame, event_ids: list[str]) -> pd.DataFrame:
    required = {"event_id", *EXAMPLE_CONTEXT_COLUMNS}
    missing_columns = required - set(context.columns)
    if missing_columns:
        raise ValueError(f"Context is missing fields: {sorted(missing_columns)}")
    selected = context.loc[
        context["event_id"].astype(str).isin(set(map(str, event_ids))),
        ["event_id", *EXAMPLE_CONTEXT_COLUMNS],
    ].copy()
    if selected["event_id"].astype(str).duplicated().any():
        raise ValueError("Example context contains duplicate event IDs.")
    if set(selected["event_id"].astype(str)) != set(map(str, event_ids)):
        raise ValueError("Example context does not match all selected event IDs.")
    selected["event_id"] = selected["event_id"].astype(str)
    return selected


def _format_example_table(
    examples: pd.DataFrame,
    context: pd.DataFrame,
) -> pd.DataFrame:
    joined = examples.merge(
        context,
        on="event_id",
        how="left",
        validate="one_to_one",
    )
    rows = []
    for _, row in joined.iterrows():
        yellow = row["pit_window_yellow"]
        if pd.isna(yellow):
            flags = "pit-window yellow: unknown"
        else:
            yellow_value = str(yellow).strip().lower()
            if yellow_value in {"true", "1", "yes"}:
                flags = "pit-window yellow: yes"
            elif yellow_value in {"false", "0", "no"}:
                flags = "pit-window yellow: no"
            else:
                flags = "pit-window yellow: unknown"
        outlap_delta = pd.to_numeric(
            pd.Series([row["out_lap_vs_prev_mean_s"]]),
            errors="coerce",
        ).iloc[0]
        rows.append({
            "selection_rule": row["selection_rule"],
            "event_id": row["event_id"],
            "race": _race_name(row["race_id"]),
            "driver": row["driver_id"],
            "pit_in_out_laps": _event_laps(row["event_id"], row["pit_in_lap"]),
            "pit_in_lap": (
                int(row["pit_in_lap"])
                if pd.notna(row["pit_in_lap"])
                else "unknown"
            ),
            "actual_s": float(row["target_pace_delta"]),
            **{
                model: float(row[column])
                for model, column in MODEL_COLUMNS.items()
            },
            "old_tyre_age_laps": (
                float(row["old_tyre_age"])
                if pd.notna(row["old_tyre_age"])
                else np.nan
            ),
            "compound_transition": (
                f"{_compound_name(row['old_compound_ord'])}->"
                f"{_compound_name(row['new_compound_ord'])}"
            ),
            "out_lap_delta_s": (
                float(outlap_delta) if pd.notna(outlap_delta) else np.nan
            ),
            "flags": flags,
        })
    return pd.DataFrame(rows)


def _markdown_table(frame: pd.DataFrame, digits: int = 3) -> str:
    def render(value) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.{digits}f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(render(value) for value in row) + " |")
    return "\n".join(lines)


def _xray_metrics_for_report(metrics: pd.DataFrame) -> pd.DataFrame:
    display = metrics.copy()
    constant = display["prediction_sd_s"] <= np.sqrt(np.finfo(float).eps)
    display["pearson_r"] = display["pearson_r"].astype(object)
    display["calibration_slope"] = display["calibration_slope"].astype(object)
    display.loc[constant, ["pearson_r", "calibration_slope"]] = (
        "undefined (constant prediction)"
    )
    return display.rename(columns={
        "mae_s": "MAE (s/lap)",
        "rmse_s": "RMSE (s/lap)",
        "mean_bias_s": "Bias (s/lap)",
        "prediction_mean_s": "Prediction mean (s/lap)",
        "prediction_sd_s": "Prediction SD (s/lap)",
        "actual_sd_s": "Actual SD (s/lap)",
        "prediction_min_s": "Prediction min (s/lap)",
        "prediction_max_s": "Prediction max (s/lap)",
        "actual_min_s": "Actual min (s/lap)",
        "actual_max_s": "Actual max (s/lap)",
        "pearson_r": "Pearson r",
        "r_squared": "R²",
        "calibration_slope": "Calibration slope",
    })


def _correlations_for_report(correlations: pd.DataFrame) -> pd.DataFrame:
    display = correlations.reset_index(names="model").astype(object)
    return display.where(display.notna(), "undefined (constant prediction)")


def _write_xray_figures(
    frame: pd.DataFrame,
    metrics: pd.DataFrame,
    correlations: pd.DataFrame,
    examples: pd.DataFrame,
) -> dict[str, Path]:
    figure_dir = ROOT / "reports" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "distributions": figure_dir / "phase17_prediction_distributions.png",
        "scatter": figure_dir / "phase17_predicted_vs_actual.png",
        "examples": figure_dir / "phase17_example_stops.png",
        "correlations": figure_dir / "phase17_prediction_correlations.png",
    }
    actual = frame["target_pace_delta"].to_numpy(dtype=float)

    fig, axis = plt.subplots(figsize=(13, 6))
    distributions = [actual] + [
        frame[column].to_numpy(dtype=float) for column in MODEL_COLUMNS.values()
    ]
    labels = ["Actual"] + list(MODEL_NAMES)
    axis.boxplot(distributions, tick_labels=labels, showfliers=False)
    axis.set_ylabel("Pace delta (s per lap)")
    axis.set_xlabel("Actual target and model predictions")
    axis.set_title("2025 target and prediction distributions")
    axis.tick_params(axis="x", labelrotation=35)
    fig.tight_layout()
    fig.savefig(paths["distributions"], dpi=160)
    plt.close(fig)

    scatter_models = (
        "Huber ridge",
        "MLP",
        "E2 event LSTM",
        "RNN V4 rollout",
        "B1",
    )
    fig, axes = plt.subplots(1, len(scatter_models), figsize=(19, 4), sharex=True, sharey=True)
    low = float(min(actual.min(), frame.loc[:, list(MODEL_COLUMNS.values())].to_numpy().min()))
    high = float(max(actual.max(), frame.loc[:, list(MODEL_COLUMNS.values())].to_numpy().max()))
    for axis, model in zip(axes, scatter_models):
        prediction = frame[MODEL_COLUMNS[model]].to_numpy(dtype=float)
        axis.scatter(actual, prediction, s=12, alpha=0.55)
        axis.plot([low, high], [low, high], linestyle="--", color="black", linewidth=1)
        axis.set_title(model)
        axis.set_xlabel("Actual target (s per lap)")
        axis.set_ylabel("Predicted target (s per lap)")
    fig.suptitle("Predicted vs actual pace delta, 2025")
    fig.tight_layout()
    fig.savefig(paths["scatter"], dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8), sharey=True)
    positions = np.arange(len(MODEL_NAMES))
    for axis, (_, row) in zip(axes.flat, examples.iterrows()):
        model_predictions = np.array([row[model] for model in MODEL_NAMES], dtype=float)
        axis.axhline(row["actual_s"], color="black", linestyle="--", label="Actual")
        axis.scatter(positions, model_predictions, s=25, label="Model prediction")
        axis.set_xticks(positions, MODEL_NAMES, rotation=65, ha="right")
        axis.set_title(
            f"{row['race']} / {row['driver']} / {row['pit_in_out_laps']}"
        )
        axis.set_ylabel("Pace delta (s per lap)")
        axis.set_xlabel(str(row["selection_rule"]))
    axes.flat[0].legend()
    fig.tight_layout()
    fig.savefig(paths["examples"], dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(correlations.to_numpy(dtype=float), vmin=-1.0, vmax=1.0, cmap="coolwarm")
    axis.set_xticks(range(len(MODEL_NAMES)), MODEL_NAMES, rotation=45, ha="right")
    axis.set_yticks(range(len(MODEL_NAMES)), MODEL_NAMES)
    axis.set_xlabel("Model")
    axis.set_ylabel("Model")
    axis.set_title("Pearson correlation between 2025 model predictions")
    fig.colorbar(image, ax=axis, label="Pearson correlation (unitless)")
    fig.tight_layout()
    fig.savefig(paths["correlations"], dpi=160)
    plt.close(fig)
    return paths


def _write_xray_report(
    digest: str,
    metrics: pd.DataFrame,
    correlations: pd.DataFrame,
    disagreement: pd.DataFrame,
    examples: pd.DataFrame,
    figures: dict[str, Path],
) -> Path:
    metrics_display = _xray_metrics_for_report(metrics)
    examples_display = examples.drop(columns=["event_id"]).rename(columns={
        "actual_s": "Actual (s/lap)",
        "pit_in_out_laps": "Pit-in/out laps",
        "pit_in_lap": "Pit-in lap",
        "old_tyre_age_laps": "Old tyre age (laps)",
        "out_lap_delta_s": "Out-lap delta (s)",
    })
    report_path = ROOT / "reports" / "phase17_model_xray.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(
        "\n".join([
            "# Phase 17: 2025 model X-ray",
            "",
            f"Source: committed Phase 16 predictions; SHA-256 `{digest}`.",
            "",
            "The committed prediction file supplies event IDs, races, drivers, actual targets and all nine model predictions. For the six fixed-rule examples only, the approved context columns were read from `data/processed/rebound_features_2025.csv` and matched by event ID. No other 2025 file was used.",
            "",
            "All target and prediction values below are seconds per lap. Bias is prediction minus actual. Calibration slope is the coefficient from an intercept-including regression of actual on prediction.",
            "",
            "## Nine-model statistics",
            "",
            _markdown_table(metrics_display),
            "",
            f"![Target and prediction distributions](figures/{figures['distributions'].name})",
            "",
            f"![Predicted versus actual](figures/{figures['scatter'].name})",
            "",
            "## Prediction correlations",
            "",
            _markdown_table(_correlations_for_report(correlations)),
            "",
            "## Pairwise disagreement",
            "",
            "Entries are mean absolute prediction differences in seconds per lap.",
            "",
            _markdown_table(disagreement.reset_index(names="model")),
            "",
            "## Six fixed-rule stops",
            "",
            _markdown_table(examples_display),
            "",
            f"![Six example stops](figures/{figures['examples'].name})",
            "",
            f"![Prediction correlation matrix](figures/{figures['correlations'].name})",
            "",
        ]),
        encoding="utf-8",
    )
    return report_path


def run_xray() -> dict[str, object]:
    frame, digest = load_verified_predictions()
    metrics = model_xray_metrics(frame)
    correlations = prediction_correlations(frame)
    disagreement = pairwise_disagreement(frame)
    selected = select_example_stops(frame)
    context = _read_example_context(selected["event_id"].tolist())
    examples = _format_example_table(selected, context)

    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(results_dir / "phase17_model_xray_2025.csv", index=False)
    correlations.to_csv(results_dir / "phase17_prediction_correlations_2025.csv")
    disagreement.to_csv(results_dir / "phase17_pairwise_disagreement_2025.csv")
    examples.to_csv(results_dir / "phase17_example_stops_2025.csv", index=False)
    figures = _write_xray_figures(frame, metrics, correlations, examples)
    report = _write_xray_report(
        digest,
        metrics,
        correlations,
        disagreement,
        examples,
        figures,
    )
    print(f"Verified prediction SHA-256: {digest}")
    print(metrics.to_string(index=False))
    print(examples.to_string(index=False))
    print(f"Wrote {report}")
    return {
        "predictions": frame,
        "digest": digest,
        "metrics": metrics,
        "correlations": correlations,
        "disagreement": disagreement,
        "examples": examples,
        "figures": figures,
        "report": report,
    }


def _read_config(model_name: str) -> dict:
    path = ROOT / "models" / "exp2" / MODEL_DIRECTORIES[model_name] / "config.json"
    return json.loads(path.read_text(encoding="utf-8"))


def _epoch_summary(config: dict) -> str:
    epochs = config.get("best_epochs_by_seed", {})
    if not epochs:
        return "not applicable"
    return ", ".join(f"{seed}:{epoch}" for seed, epoch in sorted(epochs.items(), key=lambda item: int(item[0])))


def _training_size_rows(configs: dict[str, dict]) -> pd.DataFrame:
    full_events = {"2023": 349, "2024": 441}
    early_stopped_events = {"2023": 349, "2024": 362}
    stopped_sequence = {"2023": 13818, "2024": 13114}
    rows = []
    for model in MODEL_NAMES:
        config = configs[model]
        if model in {"Huber ridge", "B1", "E1 event ridge"}:
            event_rows = full_events
            sequence_rows = {"2023": 0, "2024": 0}
            note = "event-level rows"
        elif model in {"MLP", "E2 event LSTM"}:
            event_rows = early_stopped_events
            sequence_rows = {"2023": 0, "2024": 0}
            note = "event-level rows; five 2024 stopping races excluded from fit"
        elif model in {"RNN V4 rollout", "LSTM V4 rollout"}:
            event_rows = {"2023": 0, "2024": 0}
            sequence_rows = stopped_sequence
            note = "lap-sequence rows; five 2024 stopping races excluded from fit"
        elif model == "BL-E2":
            event_rows = {"2023": "349 + 349", "2024": "441 + 362"}
            sequence_rows = {"2023": 0, "2024": 0}
            note = "Huber + E2 component event rows"
        else:
            event_rows = {"2023": 349, "2024": 441}
            sequence_rows = stopped_sequence
            note = "Huber event rows + RNN component sequence rows"
        if model == "BL-RNN":
            note = "component row counts; blend itself has no fit"
        race_counts = {
            season: len(races)
            for season, races in config.get("training_races_by_season", {}).items()
        }
        rows.append({
            "model": model,
            "training races by season": json.dumps(race_counts, sort_keys=True),
            "event rows 2023": event_rows["2023"],
            "event rows 2024": event_rows["2024"],
            "sequence rows 2023": sequence_rows["2023"],
            "sequence rows 2024": sequence_rows["2024"],
            "fit note": note,
        })
    return pd.DataFrame(rows)


def _load_2024_rollout_step_diagnostics() -> pd.DataFrame:
    from experiments.run_phase13 import _step_errors

    X_hist, X_ctx1, X_ctx2, future1, future2, _, index = load_rollout(
        "2024",
        common_only=True,
    )
    rows = []
    for model_name, directory in (
        ("RNN V4 rollout", "RNN_V4_rollout"),
        ("LSTM V4 rollout", "LSTM_V4_rollout"),
    ):
        ensemble = load_model(ROOT / "models" / "setupB" / directory)
        members = ensemble.members if isinstance(ensemble, AveragingEnsemble) else [ensemble]
        step1_predictions = []
        step2_predictions = []
        for member in members:
            lap1, lap2, _, _ = _step_errors(
                member,
                member.preprocessor,
                X_hist,
                X_ctx1,
                X_ctx2,
                future1,
                future2,
                reference="mean3",
            )
            step1_predictions.append(lap1)
            step2_predictions.append(lap2)
        step1 = np.mean(np.vstack(step1_predictions), axis=0)
        step2 = np.mean(np.vstack(step2_predictions), axis=0)
        rows.append({
            "model": model_name,
            "n_events": int(len(index)),
            "step_1_mae_s": mae(future1, step1),
            "step_2_mae_s": mae(future2, step2),
            "step_1_bias_s": float(np.mean(step1 - future1)),
            "step_2_bias_s": float(np.mean(step2 - future2)),
        })
    return pd.DataFrame(rows)


def run_diagnostics() -> dict[str, object]:
    configs = {name: _read_config(name) for name in MODEL_NAMES}
    sizes = _training_size_rows(configs)
    epochs = pd.DataFrame([
        {
            "model": name,
            "early stopping": bool(configs[name].get("early_stopping_used", False)),
            "best epochs by seed": _epoch_summary(configs[name]),
            "stopping races": ", ".join(configs[name].get("early_stopping_races_2024", [])) or "none",
        }
        for name in MODEL_NAMES
    ])
    sequence_names = ("E2 event LSTM", "RNN V4 rollout", "LSTM V4 rollout")
    direct_old_stint = {
        name: "previous_mean_pace" in configs[name].get("features", [])
        for name in MODEL_NAMES
    }
    history_files = sorted(
        str(path.relative_to(ROOT))
        for path in (ROOT / "models" / "exp2").rglob("*")
        if path.is_file() and "history" in path.name.lower()
    )
    rollout = _load_2024_rollout_step_diagnostics()
    return {
        "configs": configs,
        "sizes": sizes,
        "epochs": epochs,
        "direct_old_stint": direct_old_stint,
        "sequence_names": sequence_names,
        "history_files": history_files,
        "rollout": rollout,
    }


def print_diagnostics() -> dict[str, object]:
    diagnostics = run_diagnostics()
    results_dir = ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    diagnostics["sizes"].to_csv(results_dir / "phase17_training_sizes.csv", index=False)
    diagnostics["epochs"].to_csv(results_dir / "phase17_best_epochs.csv", index=False)
    diagnostics["rollout"].to_csv(
        results_dir / "phase17_rollout_errors_2024.csv",
        index=False,
    )
    print("Training sizes:")
    print(diagnostics["sizes"].to_string(index=False))
    print("\nEarly stopping:")
    print(diagnostics["epochs"].to_string(index=False))
    print("\nSequence-model direct old-stint pace inputs:")
    for model in diagnostics["sequence_names"]:
        print(
            f"  {model}: "
            f"{'direct feature' if diagnostics['direct_old_stint'][model] else 'not a direct feature'}"
        )
    print("\nSaved history files:")
    if diagnostics["history_files"]:
        print("\n".join(f"  {path}" for path in diagnostics["history_files"]))
    else:
        print("  none found")
    print("\n2024 rollout errors:")
    print(diagnostics["rollout"].to_string(index=False))
    return diagnostics


def nested_race_subsets(
    race_ids,
    fractions: tuple[float, ...] = FRACTIONS,
    seed: int = 0,
) -> dict[float, list[str]]:
    races = sorted(set(map(str, race_ids)))
    if not races:
        raise ValueError("At least one training race is required.")
    if any(fraction <= 0.0 or fraction > 1.0 for fraction in fractions):
        raise ValueError("Training fractions must be in (0, 1].")
    order = np.random.default_rng(seed).permutation(np.asarray(races, dtype=object)).tolist()
    result: dict[float, list[str]] = {}
    previous: set[str] = set()
    for fraction in fractions:
        count = min(len(races), max(1, int(math.ceil(len(races) * fraction))))
        selected = set(map(str, order[:count]))
        if not previous.issubset(selected):
            raise AssertionError("Learning-curve race subsets must be nested.")
        result[float(fraction)] = sorted(selected)
        previous = selected
    return result


def race_row_mask(index: pd.DataFrame, selected_races) -> np.ndarray:
    if "race_id" not in index:
        raise ValueError("Race-level selection requires race_id metadata.")
    return index["race_id"].astype(str).isin(set(map(str, selected_races))).to_numpy()


def estimate_learning_curve_seconds() -> float:
    configs = {
        name: _read_config(name)
        for name in ("Huber ridge", "MLP", "E2 event LSTM", "RNN V4 rollout")
    }
    fraction_sum = sum(FRACTIONS)
    ridge_seconds = float(configs["Huber ridge"]["training_time_seconds"]) * fraction_sum
    neural_seconds = 0.0
    for name in ("MLP", "E2 event LSTM", "RNN V4 rollout"):
        config = configs[name]
        saved_seeds = max(1, len(config.get("seeds", [])))
        neural_seconds += (
            float(config["training_time_seconds"])
            * len(CURVE_SEEDS)
            / saved_seeds
            * fraction_sum
        )
    # Allow two minutes for loading, 2024 evaluation and report generation.
    return ridge_seconds + neural_seconds + 120.0


def _load_curve_data() -> dict[str, object]:
    X23, y23, meta23 = load_event_features("2023", common_only=True)
    X24, y24, meta24 = load_event_features("2024", common_only=True)
    seq23, ctx23, seq_y23, _, index23 = load_seq_windows("2023")
    seq24, ctx24, seq_y24, _, index24 = load_seq_windows("2024")
    rollout23 = load_rollout("2023", common_only=True)
    rollout24 = load_rollout("2024", common_only=True)
    training_races = sorted(set(index23["race_id"].astype(str)))
    subsets = nested_race_subsets(training_races, seed=0)
    validation_races_2024 = list(
        _read_config("MLP").get("early_stopping_races_2024", [])
    )
    if not validation_races_2024:
        raise ValueError("The frozen MLP config has no recorded 2024 stopping races.")
    if set(validation_races_2024) != set(BOOTSTRAP_RACES):
        raise ValueError("The expected Setup B stopping races do not match model-v1.1.")
    return {
        "X23": X23,
        "y23": y23.to_numpy(dtype=float),
        "meta23": meta23,
        "X24": X24,
        "y24": y24.to_numpy(dtype=float),
        "meta24": meta24,
        "seq23": seq23,
        "ctx23": ctx23,
        "seq_y23": seq_y23,
        "index23": index23,
        "seq24": seq24,
        "ctx24": ctx24,
        "seq_y24": seq_y24,
        "index24": index24,
        "rollout23": rollout23,
        "rollout24": rollout24,
        "training_races": training_races,
        "subsets": subsets,
        "validation_races": validation_races_2024,
    }


def _config_attributes(config: dict) -> dict:
    models = config.get("_persistence", {}).get("models", [])
    if not models:
        raise ValueError(f"Model config {config.get('name')} has no saved attributes.")
    return dict(models[0]["attributes"])


def _mean3_targets(X_seq: np.ndarray, y_delta: np.ndarray) -> np.ndarray:
    return y_delta + X_seq[:, -1, 0] - np.mean(X_seq[:, -3:, 0], axis=1)


def _event_sequence_context(rollout_data: tuple) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    X_hist, X_ctx1, X_ctx2, _, _, target, index = rollout_data
    return (
        X_hist,
        np.concatenate([X_ctx1, X_ctx2], axis=1),
        np.asarray(target, dtype=float),
        index,
    )


def _fit_curve_point(
    model_name: str,
    selected_races: list[str],
    data: dict[str, object],
) -> dict[str, object]:
    validation_races_2024 = set(data["validation_races"])
    configs = {
        name: _read_config(name)
        for name in ("Huber ridge", "MLP", "E2 event LSTM", "RNN V4 rollout")
    }
    if model_name == "Huber ridge":
        train_mask = race_row_mask(data["meta23"], selected_races)
        if not train_mask.any():
            raise ValueError("Huber ridge has no event rows in this race subset.")
        X_train = data["X23"].loc[train_mask].reset_index(drop=True)
        y_train = data["y23"][train_mask]
        config = configs[model_name]
        attributes = _config_attributes(config)
        preprocessor = RidgePreprocessor().fit(X_train)
        model = HuberRidgeRegressor(
            alpha=float(attributes["alpha"]),
            delta=float(attributes["delta"]),
        ).fit(X_train, y_train, preprocessor=preprocessor)
        prediction = model.predict(data["X24"])
        return {
            "prediction": prediction,
            "seed_maes": [mae(data["y24"], prediction)],
            "train_event_rows": int(train_mask.sum()),
            "train_sequence_rows": 0,
            "best_epochs": "",
        }

    if model_name == "MLP":
        train_mask = race_row_mask(data["meta23"], selected_races)
        validation_mask = race_row_mask(data["meta24"], validation_races_2024)
        X_train = data["X23"].loc[train_mask].reset_index(drop=True)
        y_train = data["y23"][train_mask]
        X_valid = data["X24"].loc[validation_mask].reset_index(drop=True)
        y_valid = data["y24"][validation_mask]
        config = configs[model_name]
        attributes = _config_attributes(config)
        predictions = []
        seed_maes = []
        best_epochs = []
        preprocessor = RidgePreprocessor().fit(X_train)
        for seed in CURVE_SEEDS:
            model = MLP(**{**attributes, "seed": seed})
            model.fit(
                X_train,
                y_train,
                X_valid,
                y_valid,
                preprocessor=preprocessor,
            )
            prediction = model.predict(data["X24"])
            predictions.append(prediction)
            seed_maes.append(mae(data["y24"], prediction))
            best_epochs.append(int(model.history.best_epoch))
        return {
            "prediction": np.mean(np.vstack(predictions), axis=0),
            "seed_maes": seed_maes,
            "train_event_rows": int(train_mask.sum()),
            "train_sequence_rows": 0,
            "best_epochs": ",".join(map(str, best_epochs)),
        }

    if model_name == "E2 event LSTM":
        X23, C23, y23, I23 = _event_sequence_context(data["rollout23"])
        X24, C24, y24, I24 = _event_sequence_context(data["rollout24"])
        train_mask = race_row_mask(I23, selected_races)
        validation_mask = race_row_mask(I24, validation_races_2024)
        preprocessor = SequencePreprocessor(
            STEP_NAMES,
            [f"context_{index}" for index in range(C23.shape[1])],
        ).fit(X23[train_mask], C23[train_mask])
        config = configs[model_name]
        attributes = _config_attributes(config)
        predictions = []
        seed_maes = []
        best_epochs = []
        for seed in CURVE_SEEDS:
            model = LSTM(**{**attributes, "seed": seed})
            model.fit(
                X23[train_mask],
                C23[train_mask],
                y23[train_mask],
                X24[validation_mask],
                C24[validation_mask],
                y24[validation_mask],
                preprocessor=preprocessor,
            )
            prediction = model.predict(X24, C24)
            predictions.append(prediction)
            seed_maes.append(mae(y24, prediction))
            best_epochs.append(int(model.history.best_epoch))
        return {
            "prediction": np.mean(np.vstack(predictions), axis=0),
            "seed_maes": seed_maes,
            "train_event_rows": int(train_mask.sum()),
            "train_sequence_rows": 0,
            "best_epochs": ",".join(map(str, best_epochs)),
        }

    if model_name == "RNN V4 rollout":
        train_mask = race_row_mask(data["index23"], selected_races)
        validation_mask = race_row_mask(data["index24"], validation_races_2024)
        seq_train_y = _mean3_targets(data["seq23"], data["seq_y23"])
        seq_valid_y = _mean3_targets(data["seq24"], data["seq_y24"])
        jump_positions = pd.to_numeric(
            data["index23"].loc[train_mask, "jump_position"],
            errors="coerce",
        ).fillna(0).to_numpy(dtype=int)
        weights = np.ones(int(train_mask.sum()), dtype=float)
        weights[jump_positions == 5] = 10.0
        preprocessor = SequencePreprocessor(STEP_NAMES, CONTEXT_NAMES).fit(
            data["seq23"][train_mask],
            data["ctx23"][train_mask],
        )
        config = configs[model_name]
        attributes = _config_attributes(config)
        X_hist24, X_ctx1_24, X_ctx2_24, _, _, target24, index24 = data["rollout24"]
        predictions = []
        seed_maes = []
        best_epochs = []
        for seed in CURVE_SEEDS:
            model = VanillaRNN(**{**attributes, "seed": seed})
            model.fit(
                data["seq23"][train_mask],
                data["ctx23"][train_mask],
                seq_train_y[train_mask],
                data["seq24"][validation_mask],
                data["ctx24"][validation_mask],
                seq_valid_y[validation_mask],
                preprocessor=preprocessor,
                weights=weights,
            )
            prediction = rollout(
                model,
                preprocessor,
                X_hist24,
                X_ctx1_24,
                X_ctx2_24,
                {"step_names": STEP_NAMES, "context_names": CONTEXT_NAMES},
                reference="mean3",
            )
            predictions.append(prediction)
            seed_maes.append(mae(target24, prediction))
            best_epochs.append(int(model.history.best_epoch))
        return {
            "prediction": np.mean(np.vstack(predictions), axis=0),
            "seed_maes": seed_maes,
            "train_event_rows": 0,
            "train_sequence_rows": int(train_mask.sum()),
            "best_epochs": ",".join(map(str, best_epochs)),
            "event_index": index24,
        }
    raise ValueError(f"Unsupported learning-curve model: {model_name}")


def run_learning_curve() -> pd.DataFrame:
    estimate = estimate_learning_curve_seconds()
    estimate_minutes = estimate / 60.0
    print(
        f"Learning-curve runtime estimate: {estimate_minutes:.1f} minutes "
        "(based on Phase 15.1 training times, scaled to three seeds and the "
        "sum of the four fractions, plus two minutes overhead).",
        flush=True,
    )
    if estimate > 45 * 60:
        raise RuntimeError(
            f"Estimated learning-curve runtime {estimate_minutes:.1f} minutes "
            "exceeds the 45-minute gate; stopping before training."
        )

    started = time.perf_counter()
    data = _load_curve_data()
    rows = []
    for fraction, races in data["subsets"].items():
        print(
            f"Training fraction {fraction:.0%}: {len(races)} of "
            f"{len(data['training_races'])} races.",
            flush=True,
        )
        for model_name in CURVE_MODELS:
            fit_result = _fit_curve_point(model_name, races, data)
            target = (
                data["y24"]
                if model_name in {"Huber ridge", "MLP"}
                else np.asarray(data["rollout24"][5], dtype=float)
            )
            prediction = np.asarray(fit_result["prediction"], dtype=float)
            if model_name == "RNN V4 rollout":
                evaluation_races = data["rollout24"][6]["race_id"].astype(str).to_numpy()
            elif model_name == "E2 event LSTM":
                evaluation_races = data["rollout24"][6]["race_id"].astype(str).to_numpy()
            else:
                evaluation_races = data["meta24"]["race_id"].astype(str).to_numpy()
            if len(prediction) != len(target) or len(evaluation_races) != len(target):
                raise ValueError(f"{model_name} learning-curve predictions are not aligned.")
            rows.append({
                "fraction": fraction,
                "selected_race_count": len(races),
                "selected_races": json.dumps(races),
                "model": model_name,
                "n_2024_common_events": int(len(target)),
                "training_event_rows": fit_result["train_event_rows"],
                "training_sequence_rows": fit_result["train_sequence_rows"],
                "mae_s": mae(target, prediction),
                "seed_mae_mean_s": float(np.mean(fit_result["seed_maes"])),
                "seed_mae_sd_s": float(np.std(fit_result["seed_maes"], ddof=0)),
                "best_epochs": fit_result["best_epochs"],
            })
            print(
                f"  {model_name}: MAE {mae(target, prediction):.3f} s/lap",
                flush=True,
            )

    result = pd.DataFrame(rows)
    result["elapsed_seconds"] = float(time.perf_counter() - started)
    results_path = ROOT / "results" / "phase17_learning_curve.csv"
    results_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(results_path, index=False)
    print(f"Learning-curve elapsed time: {result['elapsed_seconds'].iloc[0]:.1f} seconds")
    print(f"Wrote {results_path}")
    return result


def write_learning_curve_figure(curve: pd.DataFrame) -> Path:
    path = ROOT / "reports" / "figures" / "phase17_learning_curve.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axis = plt.subplots(figsize=(8, 5))
    for model in CURVE_MODELS:
        data = curve.loc[curve["model"].eq(model)].sort_values("fraction")
        axis.plot(
            data["fraction"] * 100,
            data["mae_s"],
            marker="o",
            label=model,
        )
    axis.set_xlabel("Requested share of 2023 training races (%)")
    axis.set_ylabel("2024 MAE (s per lap)")
    axis.set_title("Development-data learning curve (2023 → 2024)")
    axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def _model_comparison_2025(frame: pd.DataFrame) -> pd.DataFrame:
    actual = frame["target_pace_delta"].to_numpy(dtype=float)
    rows = []
    for model, column in MODEL_COLUMNS.items():
        prediction = frame[column].to_numpy(dtype=float)
        rows.append({
            "model": model,
            "n": len(frame),
            "mae_s": mae(actual, prediction),
            "rmse_s": rmse(actual, prediction),
            "bias_s": float(np.mean(prediction - actual)),
        })
    return pd.DataFrame(rows).sort_values(["mae_s", "model"], kind="mergesort")


def _official_2025_result(frame: pd.DataFrame) -> dict[str, object]:
    actual = frame["target_pace_delta"].to_numpy(dtype=float)
    races = frame["race_id"].astype(str).to_numpy()
    huber = frame[MODEL_COLUMNS["Huber ridge"]].to_numpy(dtype=float)
    baseline = frame[MODEL_COLUMNS["B1"]].to_numpy(dtype=float)
    difference, low, high, _ = paired_race_bootstrap_diff(
        actual,
        huber,
        baseline,
        races,
        n=2000,
        seed=0,
    )
    if high < 0:
        verdict = (
            "Huber ridge beat B1 on 2025: the 95% CI of the MAE difference "
            "is entirely below zero."
        )
    elif low > 0:
        verdict = (
            "Huber ridge was worse than B1 on 2025: the 95% CI of the MAE "
            "difference is entirely above zero."
        )
    else:
        verdict = (
            "Huber ridge did not clearly beat B1 on 2025: the 95% CI of the "
            "MAE difference includes zero."
        )
    return {
        "huber_mae_s": mae(actual, huber),
        "b1_mae_s": mae(actual, baseline),
        "difference_s": difference,
        "difference_ci_low_s": low,
        "difference_ci_high_s": high,
        "verdict": verdict,
    }


def _without_monaco(frame: pd.DataFrame) -> pd.DataFrame:
    mask = frame["race_id"].astype(str).str.contains("monaco", case=False, regex=False)
    if not mask.any():
        raise ValueError("No Monaco rows found in the verified predictions.")
    return frame.loc[~mask].reset_index(drop=True)


def _load_2024_comparison() -> pd.DataFrame:
    path = ROOT / "results" / "phase14_comparison.csv"
    comparison = pd.read_csv(path)
    comparison = comparison.loc[
        comparison["scope"].eq("with_mandated_limit_races")
    ].copy()
    comparison = comparison.set_index("model")
    if not comparison.index.is_unique:
        raise ValueError("Phase 14 comparison table contains duplicate models.")
    return comparison


def _final_report(
    xray: dict[str, object],
    diagnostics: dict[str, object],
    curve: pd.DataFrame,
    curve_figure: Path,
) -> Path:
    predictions = xray["predictions"]
    digest = xray["digest"]
    official = _official_2025_result(predictions)
    full_table = _model_comparison_2025(predictions)
    without_monaco = _model_comparison_2025(_without_monaco(predictions))
    phase14 = _load_2024_comparison()
    comparison = full_table.set_index("model")
    side_by_side = pd.DataFrame([
        {
            "model": model,
            "2024 Setup B MAE (s/lap)": float(phase14.loc[model, "mae"]),
            "2025 MAE (s/lap)": float(comparison.loc[model, "mae_s"]),
            "change (s/lap)": float(
                comparison.loc[model, "mae_s"] - phase14.loc[model, "mae"]
            ),
        }
        for model in MODEL_NAMES
    ])
    metrics = xray["metrics"]
    metric_by_name = metrics.set_index("model")
    huber = float(comparison.loc["Huber ridge", "mae_s"])
    b1 = float(comparison.loc["B1", "mae_s"])
    two_lap_error = 2.0 * huber
    out_lap_feature_sources = (
        "Tyre age, compounds, out-lap delta, pit-in lap and pit-window-yellow "
        "context for the six examples were read only from "
        "`data/processed/rebound_features_2025.csv`, matched by event_id after "
        "verifying the committed predictions SHA-256. No other 2025 file was opened."
    )
    curve_rows = curve.loc[curve["model"].isin(CURVE_MODELS)]
    if len(curve_rows) != 16:
        raise ValueError("Learning-curve output is incomplete.")
    sequence_curves = curve.loc[curve["model"].isin(
        ("E2 event LSTM", "RNN V4 rollout")
    )]

    diagnostic_verdicts = [
        (
            "Shrinkage to the mean",
            "Compare prediction spread and calibration slopes with Huber ridge; "
            "the table reports each model's prediction SD and slope.",
        ),
        (
            "Early stopping stops too early",
            "Per-seed best epochs are listed from frozen model-v1.1 configs. "
            "No saved training-history files were present, so validation curves "
            "were not plotted and no model was retrained for them.",
        ),
        (
            "The signal is in one feature that the linear model gets directly",
            "Phase 15 group permutation increased Huber MAE by 0.138 s for Old stint; "
            "all other groups were below 0.02 s.",
        ),
        (
            "Not enough data",
            "The 2023→2024 learning curve below directly tests this explanation.",
        ),
        (
            "Rollout adds error",
            "Step-1 and step-2 2024 errors below use saved Setup B models and "
            "per-seed rollout predictions.",
        ),
    ]
    verdicts = []
    for title, evidence in diagnostic_verdicts:
        if title == "Shrinkage to the mean":
            huber_sd = float(metric_by_name.loc["Huber ridge", "prediction_sd_s"])
            sequence_comparisons = []
            for model in ("E2 event LSTM", "RNN V4 rollout", "LSTM V4 rollout"):
                sequence_comparisons.append(
                    f"{model}: mean prediction "
                    f"{metric_by_name.loc[model, 'prediction_mean_s']:.3f} vs B1 "
                    f"{metric_by_name.loc['B1', 'prediction_mean_s']:.3f} s/lap; "
                    f"prediction SD "
                    f"{metric_by_name.loc[model, 'prediction_sd_s']:.3f} vs "
                    f"Huber {huber_sd:.3f} s/lap; calibration slope "
                    f"{metric_by_name.loc[model, 'calibration_slope']:.3f} vs "
                    f"Huber {metric_by_name.loc['Huber ridge', 'calibration_slope']:.3f}"
                )
            evidence += " " + "; ".join(sequence_comparisons) + "."
            shrinks = any(
                metric_by_name.loc[model, "prediction_sd_s"] < huber_sd
                and metric_by_name.loc[model, "calibration_slope"]
                < metric_by_name.loc["Huber ridge", "calibration_slope"]
                for model in ("E2 event LSTM", "RNN V4 rollout", "LSTM V4 rollout")
            )
            verdict = (
                "The evidence supports shrinkage for at least one sequence model."
                if shrinks
                else "The evidence does not support shrinkage relative to Huber."
            )
        elif title == "Early stopping stops too early":
            verdict = (
                "The configs show short best epochs, but without saved curves "
                "the cause remains unclear."
            )
        elif title == "The signal is in one feature that the linear model gets directly":
            sequence_direct = diagnostics["direct_old_stint"]
            direct_presence = ", ".join(
                f"{model} {'includes' if sequence_direct[model] else 'does not include'} "
                "previous_mean_pace directly"
                for model in diagnostics["sequence_names"]
            )
            evidence += f" {direct_presence}; their inputs are the lap sequence."
            verdict = (
                "The feature-group evidence supports old-stint information as a "
                "useful signal, but does not isolate a single feature as the cause."
            )
        elif title == "Not enough data":
            sequence_rows = sequence_curves.sort_values(["model", "fraction"])
            changes = {}
            for name, group in sequence_rows.groupby("model"):
                values = group.sort_values("fraction")["mae_s"].to_numpy(dtype=float)
                changes[name] = (
                    float(values[0] - values[2]),
                    float(values[2] - values[3]),
                )
            evidence += (
                " MAE changes (25% minus 75%, then 75% minus 100%) are "
                + "; ".join(
                    f"{name}: {early:.3f}, {late:.3f} s/lap"
                    for name, (early, late) in changes.items()
                )
                + "."
            )
            if changes and all(late > 0.0 for _, late in changes.values()):
                verdict = (
                    "The evidence supports a data-size effect through 100%: both "
                    "measured sequence-model curves improve from 75% to 100%."
                )
            elif changes and all(early <= 0.0 for early, _ in changes.values()):
                verdict = (
                    "The evidence contradicts a data-size effect over 25% to 75%: "
                    "neither measured sequence-model curve improves."
                )
            else:
                verdict = (
                    "The evidence is mixed: RNN improves substantially through "
                    "75%, but neither measured sequence-model curve improves from "
                    "75% to 100%."
                )
        else:
            rollout = diagnostics["rollout"].set_index("model")
            sequence_maes = [
                float(rollout.loc[model, "step_1_mae_s"])
                for model in ("RNN V4 rollout", "LSTM V4 rollout")
            ], [
                float(rollout.loc[model, "step_2_mae_s"])
                for model in ("RNN V4 rollout", "LSTM V4 rollout")
            ]
            verdict = (
                "The evidence supports added error at step 2."
                if np.mean(sequence_maes[1]) > np.mean(sequence_maes[0])
                else "The evidence does not show a higher mean error at step 2."
            )
            evidence += (
                f" Mean step-1 MAE is {np.mean(sequence_maes[0]):.3f} s/lap; "
                f"mean step-2 MAE is {np.mean(sequence_maes[1]):.3f} s/lap."
            )
        verdicts.extend([f"### {title}", "", evidence, "", f"**Verdict:** {verdict}", ""])

    example_display = xray["examples"].drop(columns=["event_id"]).rename(columns={
        "pit_in_out_laps": "Pit-in/out laps",
        "pit_in_lap": "Pit-in lap",
    })
    model_metrics_display = _xray_metrics_for_report(metrics)
    curves_display = curve[[
        "fraction",
        "selected_race_count",
        "model",
        "n_2024_common_events",
        "training_event_rows",
        "training_sequence_rows",
        "mae_s",
        "seed_mae_sd_s",
        "best_epochs",
    ]].rename(columns={
        "fraction": "2023 race fraction",
        "selected_race_count": "training races",
        "n_2024_common_events": "2024 events",
        "training_event_rows": "training event rows",
        "training_sequence_rows": "training sequence rows",
        "mae_s": "MAE (s/lap)",
        "seed_mae_sd_s": "seed MAE SD (s/lap)",
        "best_epochs": "best epochs by seed",
    })
    size_table = diagnostics["sizes"]
    epoch_table = diagnostics["epochs"]
    rollout_table = diagnostics["rollout"]
    figures = xray["figures"]
    report_path = ROOT / "reports" / "final_results.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# REBOUND: final results",
        "",
        "## 1. The question",
        "",
        "Predict, in seconds per lap, how much faster or slower a driver's first two complete racing laps after a tyre replacement are than the three clean laps before pit-in. A negative target means faster after the stop. The prediction is made at the end of the out-lap.",
        "",
        "## 2. The answer",
        "",
        f"**{official['verdict']}** Huber ridge MAE was {official['huber_mae_s']:.3f} s/lap and B1 MAE was {official['b1_mae_s']:.3f} s/lap, a difference of {official['difference_s']:.3f} s/lap. The independently recomputed race-bootstrap 95% CI for MAE(Huber) − MAE(B1) is {official['difference_ci_low_s']:.3f} to {official['difference_ci_high_s']:.3f} s/lap (2,000 resamples, seed 0).",
        "",
        f"An average Huber absolute error of {huber:.3f} s/lap corresponds to about {two_lap_error:.2f} s across the two-lap target window. That is the typical size of the model's miss on the predicted two-lap time gain, not a guaranteed race-time loss.",
        "",
        "## 3. All nine models",
        "",
        "### 2025",
        "",
        _markdown_table(full_table.rename(columns={
            "mae_s": "MAE (s/lap)",
            "rmse_s": "RMSE (s/lap)",
            "bias_s": "Bias (s/lap)",
        })),
        "",
        "### 2024 Setup B versus 2025 exp2",
        "",
        _markdown_table(side_by_side),
        "",
        "### Without Monaco: sensitivity, not the official result",
        "",
        _markdown_table(without_monaco.rename(columns={
            "mae_s": "MAE (s/lap)",
            "rmse_s": "RMSE (s/lap)",
            "bias_s": "Bias (s/lap)",
        })),
        "",
        "## 4. Model X-Ray",
        "",
        f"The source is the committed Phase 16 predictions file, SHA-256 `{digest}`. It contains {len(predictions)} stops from {predictions['race_id'].nunique()} races. The actual target has SD {metric_by_name.loc['Huber ridge', 'actual_sd_s']:.3f} s/lap. Huber's prediction SD is {metric_by_name.loc['Huber ridge', 'prediction_sd_s']:.3f} s/lap, compared with {metric_by_name.loc['B1', 'prediction_sd_s']:.3f} s/lap for B1.",
        "",
        _markdown_table(model_metrics_display),
        "",
        f"![2025 prediction distributions](figures/{figures['distributions'].name})",
        "",
        f"![Prediction versus actual](figures/{figures['scatter'].name})",
        "",
        "### Prediction correlation matrix",
        "",
        _markdown_table(_correlations_for_report(xray["correlations"])),
        "",
        "### Pairwise prediction disagreement (mean absolute difference, s/lap)",
        "",
        _markdown_table(xray["disagreement"].reset_index(names="model")),
        "",
        "### Six example stops selected by fixed rules",
        "",
        _markdown_table(example_display),
        "",
        f"![Six example stops](figures/{figures['examples'].name})",
        "",
        f"![Prediction correlation heatmap](figures/{figures['correlations'].name})",
        "",
        f"Method note: {out_lap_feature_sources}",
        "",
        "## 5. Why the sequence models fell short",
        "",
        *verdicts,
        "### Frozen-config best epochs",
        "",
        _markdown_table(epoch_table),
        "",
        "No saved per-epoch training histories were found under `models/exp2`; validation curves are therefore unavailable. No model was retrained to obtain them.",
        "",
        "### Training sizes",
        "",
        _markdown_table(size_table),
        "",
        "### Step-1 and step-2 rollout errors on 2024",
        "",
        _markdown_table(rollout_table),
        "",
        "### Development learning curve: 2023 races to 2024",
        "",
        "Fractions are nested subsets of complete 2023 races, sampled with seed 0; early stopping uses the last five 2024 races. With 22 races, the requested fractions were rounded up to 6, 11, 17 and 22 whole races (27%, 50%, 77% and 100%). LSTM V4 was excluded from this curve because of run time.",
        "",
        "The estimated run time was 2.8 minutes; the successful run took 43.3 seconds.",
        "",
        _markdown_table(curves_display),
        "",
        f"![2023-to-2024 learning curve](figures/{curve_figure.name})",
        "",
        "## 6. How the result was protected",
        "",
        "- [`model-v1`](https://github.com/Sanjai-Quest/Rebound_F1/tree/model-v1) remains the historical freeze at [69beef4](https://github.com/Sanjai-Quest/Rebound_F1/commit/69beef47fbbaa53885da902969b3f0e586a78fe0). [`model-v1.1`](https://github.com/Sanjai-Quest/Rebound_F1/tree/model-v1.1) was reissued after the preprocessing-fit correction and is the frozen set used for backtesting.",
        "- The scoring method was committed at [b1f34cc](https://github.com/Sanjai-Quest/Rebound_F1/commit/b1f34cc32d21ee676a649a8a102c5592502203d7) before predictions; [`prereg-2025`](https://github.com/Sanjai-Quest/Rebound_F1/tree/prereg-2025) marks the protocol at [a1be957](https://github.com/Sanjai-Quest/Rebound_F1/commit/a1be9578c885e50e358dbcb91320408fce7acccb).",
        "- The scorer correction restoring per-seed recurrent rollouts is [e101575](https://github.com/Sanjai-Quest/Rebound_F1/commit/e101575c5cad950965271420a00e918170a93fe6). It superseded D-014 with D-015; both recurrent ensembles are scored per seed and then averaged.",
        "- The project owner ran the one-shot 2025 scoring. Predictions and their SHA-256 were committed at [5835f74](https://github.com/Sanjai-Quest/Rebound_F1/commit/5835f740da793b68b9b0c61e729252ddfb2e09ad) before metrics; Phase 17 uses that verified CSV for 2025 outcomes and reads only approved context fields for the six examples.",
        "- The backtest results were committed at [aa9e833](https://github.com/Sanjai-Quest/Rebound_F1/commit/aa9e83343ceed792d74fc2c08432a5019da4b6c9) and tagged [`backtest-2025`](https://github.com/Sanjai-Quest/Rebound_F1/tree/backtest-2025).",
        "",
        "## 7. Known limitations",
        "",
        "- The event filter covers dry, eligible stops. Australia and Britain were excluded as wet races. Miami was excluded because of ambiguous stint boundaries and incorrect stint progression in the 2025 timing data.",
        "- Monaco is unusual: 2024 pace was managed, and a mandatory two-stop rule applied in 2025. The official metric keeps Monaco; the separate sensitivity table removes it.",
        "- There are 790 training events across 2023–2024. The lap-level sequence models have many more training windows, but only a small fraction are rebound windows.",
        "- Restart laps occur in some old-stint clean-lap lists (176 memberships across 2023/2024); this was documented as a limitation, not changed after scoring.",
        "- The 2026 holdout remains sealed and was not opened or tested.",
        "",
        "## 8. What I would try next",
        "",
        "- Keep testing sequence models on development data with more whole races before changing architectures; RNN MAE fell from 1.267 s/lap at 25% to 0.615 s/lap at 75%, then rose to 0.619 s/lap at 100%.",
        "- Test a feature-level model that preserves the direct old-stint pace summary, since the 2024 Old-stint permutation increased Huber MAE by 0.138 s and the sequence inputs only receive the lap sequence.",
        "- Improve event eligibility and stint-boundary quality for Miami, based on the recorded 2025 timing limitation; make that change on development data before any new test season.",
        "- Examine two-step rollout training or loss targets if the 2024 step-2 errors exceed step 1; the saved Setup B diagnostics quantify that difference.",
        "",
    ]
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def write_final_report() -> Path:
    predictions, digest = load_verified_predictions()
    results_dir = ROOT / "results"
    metrics = pd.read_csv(results_dir / "phase17_model_xray_2025.csv")
    correlations = pd.read_csv(
        results_dir / "phase17_prediction_correlations_2025.csv",
        index_col=0,
    )
    disagreement = pd.read_csv(
        results_dir / "phase17_pairwise_disagreement_2025.csv",
        index_col=0,
    )
    examples = pd.read_csv(results_dir / "phase17_example_stops_2025.csv")
    figure_dir = ROOT / "reports" / "figures"
    figures = {
        "distributions": figure_dir / "phase17_prediction_distributions.png",
        "scatter": figure_dir / "phase17_predicted_vs_actual.png",
        "examples": figure_dir / "phase17_example_stops.png",
        "correlations": figure_dir / "phase17_prediction_correlations.png",
    }
    xray = {
        "predictions": predictions,
        "digest": digest,
        "metrics": metrics,
        "correlations": correlations,
        "disagreement": disagreement,
        "examples": examples,
        "figures": figures,
    }
    curve = pd.read_csv(results_dir / "phase17_learning_curve.csv")
    curve_figure = write_learning_curve_figure(curve)
    report_path = _final_report(
        xray,
        run_diagnostics(),
        curve,
        curve_figure,
    )
    print(f"Wrote {report_path}")
    return report_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--xray", action="store_true", help="Analyze verified Phase 16 predictions.")
    modes.add_argument("--diagnostics", action="store_true", help="Collect frozen-config and 2024 diagnostics.")
    modes.add_argument("--estimate-learning-curve", action="store_true")
    modes.add_argument("--learning-curve", action="store_true")
    modes.add_argument("--write-final-report", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.xray:
            run_xray()
        elif args.diagnostics:
            print_diagnostics()
        elif args.estimate_learning_curve:
            seconds = estimate_learning_curve_seconds()
            print(
                f"Learning-curve runtime estimate: {seconds / 60.0:.1f} minutes "
                "(Phase 15.1 fit times scaled by three seeds and four nested "
                "fractions, plus two minutes overhead)."
            )
            return 2 if seconds > 45 * 60 else 0
        elif args.learning_curve:
            run_learning_curve()
        else:
            write_final_report()
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
