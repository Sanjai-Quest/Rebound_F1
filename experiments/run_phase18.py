"""Train model-v2 and provide the owner-run 2026 scoring utilities."""

from __future__ import annotations

import argparse
import copy
import json
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

import experiments.run_phase15 as phase15
import experiments.run_phase16 as phase16
from src.data.loaders import load_event_features, load_rollout, load_seq_windows


ROOT = Path(__file__).resolve().parents[1]
FINAL_TRAINING_SEASONS = ("2023", "2024", "2025")
FINAL_MODELS = ROOT / "models" / "final"
MODEL_SETS = {
    "v2": FINAL_MODELS,
    "v11": ROOT / "models" / "exp2",
}
PHASE18_SCORE_COLUMNS = tuple(
    f"{model_set}_{column}"
    for model_set in ("v2", "v11")
    for column in phase16.MODEL_COLUMNS
)


def _model_set_name(model_directory: str | Path) -> str:
    directory_name = Path(model_directory).name
    names = {"final": "v2", "exp2": "v11"}
    if directory_name not in names:
        raise ValueError(f"Unsupported Phase 18 model directory: {model_directory}")
    return names[directory_name]


def score_model_set(
    season: str | int,
    model_directory: str | Path,
) -> pd.DataFrame:
    """Score one frozen model set with the Phase 16 no-fit and rollout path."""
    season_value = str(season)
    if season_value not in {"2025", "2026"}:
        raise ValueError("Phase 18 scoring accepts 2025 reproduction or the 2026 final test.")
    if season_value == "2025" and _model_set_name(model_directory) != "v11":
        raise ValueError("2025 reproduction must use model-v1.1; model-v2 trained on 2025.")
    model_root = phase16._resolve_model_directory(model_directory)
    return phase16.score_season(
        season_value,
        model_root,
        authorize_holdout=season_value == "2026",
    )


def score_phase18_season(
    season: str | int,
    model_directories: dict[str, str | Path] | None = None,
) -> pd.DataFrame:
    """Score model-v2 and model-v1.1, or one v1.1 set for the 2025 reproduction."""
    season_value = str(season)
    if model_directories is None:
        if season_value != "2026":
            raise ValueError("Only 2026 scores both model sets; use model-v1.1 for 2025.")
        selected = MODEL_SETS
    else:
        selected = {}
        for declared_name, path in model_directories.items():
            resolved_name = _model_set_name(path)
            if declared_name != resolved_name:
                raise ValueError(
                    f"Model-set key {declared_name!r} does not match {resolved_name!r}."
                )
            selected[resolved_name] = path
        expected_sets = {"v2", "v11"} if season_value == "2026" else {"v11"}
        if set(selected) != expected_sets:
            if season_value == "2026":
                raise ValueError("2026 scoring requires both model-v2 and model-v1.1.")
            raise ValueError("The 2025 reproduction accepts model-v1.1 only.")

    frames = {
        name: score_model_set(season_value, path)
        for name, path in selected.items()
    }
    base = next(iter(frames.values()))
    identity_columns = ["event_id", "race_id", "driver_id", "target_pace_delta"]
    result = base.loc[:, identity_columns].copy()
    for name, frame in frames.items():
        if len(frame) != len(base):
            raise ValueError(f"{name} produced a different number of common events.")
        for column in identity_columns:
            left = base[column].astype(str)
            right = frame[column].astype(str)
            if not left.equals(right):
                raise ValueError(f"{name} has different {column} ordering or values.")
        for prediction_column in phase16.MODEL_COLUMNS:
            result[f"{name}_{prediction_column}"] = frame[prediction_column].to_numpy(dtype=float)
    return result


def _structural_summary(season: str) -> tuple[str, int]:
    summary, common_count = phase16._structural_summary(season)
    event_path = ROOT / "data" / "processed" / f"rebound_events_{season}.csv"
    events = pd.read_csv(event_path, usecols=["prediction_eligible"])
    eligible_count = int(phase16._truth_values(events["prediction_eligible"]).sum())
    lines = summary.splitlines()
    lines = [
        line.replace("  events:", "  common events:")
        for line in lines
    ]
    lines.insert(2, f"  eligible events: {eligible_count}")
    return "\n".join(lines), common_count


def _append_run_log(
    output_root: Path,
    timestamp: str,
    season: str,
    status: str,
    detail: str,
) -> None:
    log_path = output_root / "reports" / "phase18_run_log.md"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as stream:
        if log_path.stat().st_size == 0:
            stream.write("# Phase 18 scoring run log\n\n")
        stream.write(
            f"- {timestamp} | season={season} | status={status} | "
            f"{detail.replace(chr(10), ' ')}\n"
        )


def _write_predictions_once(
    predictions: pd.DataFrame,
    output_root: Path,
    season: str,
) -> tuple[Path, Path, str]:
    results_dir = output_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = results_dir / f"phase18_predictions_{season}.csv"
    checksum_path = results_dir / f"phase18_predictions_{season}.sha256"
    if prediction_path.exists() or checksum_path.exists():
        raise FileExistsError(
            f"One-shot scoring output already exists: {prediction_path} "
            "or its checksum file. Refusing to score again."
        )
    csv_temp = None
    hash_temp = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            newline="",
            dir=results_dir,
            suffix=".tmp",
            delete=False,
        ) as stream:
            csv_temp = Path(stream.name)
            predictions.to_csv(stream, index=False)
        digest = phase16._sha256_file(csv_temp)
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="ascii",
            newline="\n",
            dir=results_dir,
            suffix=".tmp",
            delete=False,
        ) as stream:
            hash_temp = Path(stream.name)
            stream.write(f"{digest}  {prediction_path.name}\n")
        hash_temp.rename(checksum_path)
        hash_temp = None
        csv_temp.rename(prediction_path)
        csv_temp = None
        return prediction_path, checksum_path, digest
    finally:
        if csv_temp is not None and csv_temp.exists():
            csv_temp.unlink()
        if hash_temp is not None and hash_temp.exists():
            hash_temp.unlink()


def _run_score_mode(
    season_arg: str,
    model_arg: str | None,
    output_arg: str | Path,
) -> int:
    season = str(season_arg)
    output_root = phase16._resolve_output_root(output_arg)
    timestamp = datetime.now(timezone.utc).isoformat()
    status, detail, exit_code = "failed", "scoring did not complete", 1
    try:
        if season not in {"2025", "2026"}:
            raise ValueError("Phase 18 scoring supports 2025 reproduction and 2026 final scoring.")
        prediction_path = output_root / "results" / f"phase18_predictions_{season}.csv"
        checksum_path = output_root / "results" / f"phase18_predictions_{season}.sha256"
        if prediction_path.exists() or checksum_path.exists():
            raise FileExistsError(
                f"One-shot scoring output already exists: {prediction_path}. "
                "Refusing to score again."
            )
        if season == "2025":
            if model_arg is None:
                raise ValueError("2025 reproduction requires --models models/exp2.")
            if _model_set_name(model_arg) != "v11":
                raise ValueError("2025 reproduction must use --models models/exp2.")
            model_directories = {"v11": phase16._resolve_model_directory(model_arg)}
        else:
            if model_arg is not None:
                raise ValueError("2026 scoring always uses both models/final and models/exp2.")
            model_directories = MODEL_SETS

        summary, expected_events = _structural_summary(season)
        print(summary)
        predictions = score_phase18_season(season, model_directories)
        if len(predictions) != expected_events:
            raise ValueError(
                f"Scored {len(predictions)} events but the common manifest contains "
                f"{expected_events}."
            )
        if season == "2026" and predictions.columns.tolist() != [
            "event_id",
            "race_id",
            "driver_id",
            "target_pace_delta",
            *PHASE18_SCORE_COLUMNS,
        ]:
            raise ValueError("2026 predictions do not match the pre-registered output schema.")
        prediction_path, checksum_path, digest = _write_predictions_once(
            predictions,
            output_root,
            season,
        )
        print(f"Wrote {prediction_path}")
        print(f"Wrote {checksum_path}")
        print(f"SHA-256: {digest}")
        status, detail, exit_code = "success", f"predictions={prediction_path}; sha256={digest}", 0
    except Exception as exc:
        detail = f"error={type(exc).__name__}: {exc}"
        print(f"ERROR: {detail}", file=sys.stderr)
    try:
        _append_run_log(output_root, timestamp, season, status, detail)
    except Exception as exc:
        exit_code = 1
        print(f"ERROR: unable to append Phase 18 run log: {exc}", file=sys.stderr)
    return exit_code


def _phase16_view(frame: pd.DataFrame, model_set: str) -> pd.DataFrame:
    columns = ["event_id", "race_id", "driver_id", "target_pace_delta"]
    result = frame.loc[:, columns].copy()
    for model, column in zip(phase16.MODEL_NAMES, phase16.MODEL_COLUMNS):
        source = column if not model_set else f"{model_set}_{column}"
        if source not in frame:
            raise ValueError(f"Prediction column is missing: {source}")
        result[column] = frame[source].to_numpy(dtype=float)
    return result


def _model_metrics(frame: pd.DataFrame, model_set: str = "") -> pd.DataFrame:
    actual = frame["target_pace_delta"].to_numpy(dtype=float)
    races = frame["race_id"].astype(str).to_numpy()
    rows = []
    for name in phase16.MODEL_NAMES:
        column = phase16.PREDICTION_COLUMNS[name]
        prediction_column = column if not model_set else f"{model_set}_{column}"
        prediction = frame[prediction_column].to_numpy(dtype=float)
        ci_low, ci_high = phase16.race_bootstrap_ci(
            actual,
            prediction,
            races,
            n=phase16.BOOTSTRAP_REPETITIONS,
            seed=phase16.BOOTSTRAP_SEED,
        )
        correlation = (
            float(np.corrcoef(actual, prediction)[0, 1])
            if np.std(actual) > 0 and np.std(prediction) > 0
            else float("nan")
        )
        rows.append({
            "model": name,
            "n": int(len(actual)),
            "mae_s": phase16.mae(actual, prediction),
            "mae_ci_low_s": ci_low,
            "mae_ci_high_s": ci_high,
            "rmse_s": phase16.rmse(actual, prediction),
            "median_ae_s": phase16.median_ae(actual, prediction),
            "bias_s": float(np.mean(prediction - actual)),
            "within_0_25": float(np.mean(np.abs(prediction - actual) <= 0.25)),
            "within_0_5": float(np.mean(np.abs(prediction - actual) <= 0.5)),
            "within_1_0": float(np.mean(np.abs(prediction - actual) <= 1.0)),
            "prediction_sd_s": float(np.std(prediction, ddof=1)),
            "actual_sd_s": float(np.std(actual, ddof=1)),
            "pearson_r": correlation,
        })
    summary = pd.DataFrame(rows).sort_values(
        ["mae_s", "model"],
        kind="mergesort",
    ).reset_index(drop=True)
    summary.insert(0, "rank", np.arange(1, len(summary) + 1))
    return summary


def _official_comparison(frame: pd.DataFrame, model_set: str, season: str) -> dict:
    return phase16._official_comparison(_phase16_view(frame, model_set), season)


def _paired_model_set_comparison(frame: pd.DataFrame) -> dict:
    actual = frame["target_pace_delta"].to_numpy(dtype=float)
    races = frame["race_id"].astype(str).to_numpy()
    v2 = frame["v2_huber_ridge"].to_numpy(dtype=float)
    v11 = frame["v11_huber_ridge"].to_numpy(dtype=float)
    difference, low, high, _ = phase16.paired_race_bootstrap_diff(
        actual,
        v2,
        v11,
        races,
        n=phase16.BOOTSTRAP_REPETITIONS,
        seed=phase16.BOOTSTRAP_SEED,
    )
    return {
        "difference": difference,
        "difference_ci": (low, high),
        "v2_mae": phase16.mae(actual, v2),
        "v11_mae": phase16.mae(actual, v11),
    }


def _verified_phase18_predictions(output_root: Path, season: str) -> pd.DataFrame:
    if season != "2026":
        raise ValueError("Phase 18 committed prediction verification is for 2026 only.")
    results_dir = output_root / "results"
    prediction_path = results_dir / "phase18_predictions_2026.csv"
    checksum_path = results_dir / "phase18_predictions_2026.sha256"
    if not prediction_path.is_file():
        raise FileNotFoundError(f"Predictions file is missing: {prediction_path}")
    if not checksum_path.is_file():
        raise FileNotFoundError(f"Predictions checksum is missing: {checksum_path}")
    repo_result = phase16._git_checked(["rev-parse", "--show-toplevel"], output_root)
    repo_root = Path(repo_result.stdout.strip()).resolve()
    phase16._require_committed_file(prediction_path, repo_root, "Predictions file")
    phase16._require_committed_file(checksum_path, repo_root, "Predictions checksum")
    checksum_fields = checksum_path.read_text(encoding="ascii").strip().split()
    if not checksum_fields or not re.fullmatch(r"[0-9a-fA-F]{64}", checksum_fields[0]):
        raise ValueError(f"Invalid SHA-256 file: {checksum_path}")
    actual_digest = phase16._sha256_file(prediction_path)
    if checksum_fields[0].lower() != actual_digest.lower():
        raise ValueError(
            f"Predictions SHA-256 mismatch: recorded={checksum_fields[0]}, "
            f"actual={actual_digest}."
        )
    frame = pd.read_csv(prediction_path)
    expected = [
        "event_id",
        "race_id",
        "driver_id",
        "target_pace_delta",
        *PHASE18_SCORE_COLUMNS,
    ]
    if frame.columns.tolist() != expected:
        raise ValueError(f"Predictions columns differ from the Phase 18 schema.")
    if frame.empty or frame["event_id"].isna().any():
        raise ValueError("Predictions file is empty or has missing event IDs.")
    if frame["event_id"].astype(str).duplicated().any():
        raise ValueError("Predictions file contains duplicate event IDs.")
    numeric = frame.loc[:, ["target_pace_delta", *PHASE18_SCORE_COLUMNS]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Predictions file contains non-finite targets or predictions.")
    return frame


def _flagged_race_ids(season: str) -> set[str]:
    flags = json.loads((ROOT / "configs" / "race_flags.json").read_text(encoding="utf-8"))
    races = flags.get("races")
    if not isinstance(races, dict):
        raise ValueError("configs/race_flags.json must contain a races object.")
    result = set()
    for race_id, values in races.items():
        if not str(race_id).startswith(f"{season}_") or not isinstance(values, dict):
            continue
        has_stint_limit = values.get("mandated_stint_limit_laps") is not None
        has_mandatory_stop = any(
            "mandatory" in key.lower() and "stop" in key.lower() and bool(value)
            for key, value in values.items()
        )
        if has_stint_limit or has_mandatory_stop:
            result.add(str(race_id))
    return result


def _without_races(frame: pd.DataFrame, race_ids: set[str]) -> tuple[pd.DataFrame, set[str]]:
    present = set(frame["race_id"].astype(str))
    removed = present.intersection(race_ids)
    filtered = frame.loc[~frame["race_id"].astype(str).isin(removed)].reset_index(drop=True)
    if filtered.empty:
        raise ValueError("A sensitivity filter removed every event.")
    return filtered, removed


def _phase18_analysis(frame: pd.DataFrame, model_set: str, X: pd.DataFrame) -> dict:
    return phase16._analysis_data(_phase16_view(frame, model_set), X)


def _phase18_race_metrics(frame: pd.DataFrame, model_set: str) -> pd.DataFrame:
    return phase16._race_metrics(_phase16_view(frame, model_set))


def _phase18_mean_targets(frame_2026: pd.DataFrame, frame_2025: pd.DataFrame) -> pd.DataFrame:
    rows = []
    historical_targets = {}
    for season in ("2023", "2024"):
        _, target, _ = load_event_features(season, common_only=True)
        values = target.to_numpy(dtype=float)
        historical_targets[season] = values
        rows.append({
            "season": season,
            "n": len(values),
            "mean target delta (s/lap)": float(np.mean(values)),
        })
    for season, frame in (("2025", frame_2025), ("2026", frame_2026)):
        values = frame["target_pace_delta"].to_numpy(dtype=float)
        rows.append({
            "season": season,
            "n": len(values),
            "mean target delta (s/lap)": float(np.mean(values)),
        })
    pooled = np.concatenate([
        historical_targets["2023"],
        historical_targets["2024"],
    ] + [frame_2025["target_pace_delta"].to_numpy(dtype=float)])
    rows.append({
        "season": "2023-2025 pooled",
        "n": len(pooled),
        "mean target delta (s/lap)": float(np.mean(pooled)),
    })
    return pd.DataFrame(rows)


def _write_phase18_figures(
    output_root: Path,
    frame: pd.DataFrame,
    v2_summary: pd.DataFrame,
    v11_summary: pd.DataFrame,
    race_table: pd.DataFrame,
    calibration: pd.DataFrame,
) -> dict[str, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output_root / "reports" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "comparison": figure_dir / "phase18_model_comparison.png",
        "per_race": figure_dir / "phase18_per_race_mae.png",
        "calibration": figure_dir / "phase18_calibration.png",
        "residuals": figure_dir / "phase18_huber_residuals.png",
    }

    model_names = list(phase16.MODEL_NAMES)
    positions = np.arange(len(model_names), dtype=float)
    width = 0.36
    fig, axis = plt.subplots(figsize=(13, 6))
    for offset, summary, model_set, color in (
        (-width / 2, v2_summary, "v2", "#4c78a8"),
        (width / 2, v11_summary, "v1.1", "#f58518"),
    ):
        indexed = summary.set_index("model").loc[model_names]
        axis.bar(
            positions + offset,
            indexed["mae_s"].to_numpy(dtype=float),
            width=width,
            label=model_set,
            color=color,
        )
    axis.set_xticks(positions, model_names, rotation=35, ha="right")
    axis.set_ylabel("MAE (s per lap)")
    axis.set_title("2026 model-v2 and model-v1.1 MAE")
    axis.legend()
    fig.tight_layout()
    fig.savefig(paths["comparison"], dpi=160)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(14, 6))
    x = np.arange(len(race_table), dtype=float)
    bar_width = 0.25
    for offset, model, color in (
        (-1, "Huber ridge", "#255f85"),
        (0, "B1", "#d08436"),
        (1, "E2 event LSTM", "#538b56"),
    ):
        axis.bar(
            x + offset * bar_width,
            race_table[f"{model}_mae_s"],
            width=bar_width,
            label=model,
            color=color,
        )
    axis.set_xticks(
        x,
        [f"{phase16._circuit_label(race_id)}\n(n={count})"
         for race_id, count in zip(race_table["race_id"], race_table["n"])],
        rotation=70,
        ha="right",
    )
    axis.set_ylabel("MAE (s per lap)")
    axis.set_xlabel("Race")
    axis.set_title("Per-race MAE, 2026")
    axis.legend()
    fig.tight_layout()
    fig.savefig(paths["per_race"], dpi=160)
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
    axis.set_xlabel("Mean predicted target delta (s/lap)")
    axis.set_ylabel("Mean actual target delta (s/lap)")
    axis.set_title("Huber ridge calibration by prediction decile, 2026")
    axis.legend()
    fig.tight_layout()
    fig.savefig(paths["calibration"], dpi=160)
    plt.close(fig)

    residual = (
        frame["target_pace_delta"].to_numpy(dtype=float)
        - frame["v2_huber_ridge"].to_numpy(dtype=float)
    )
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.hist(residual, bins=30, color="#7b4e8b", alpha=0.85)
    axis.set_xlabel("Residual: actual − predicted (s per lap)")
    axis.set_ylabel("Event count")
    axis.set_title("Huber ridge residual distribution, 2026")
    fig.tight_layout()
    fig.savefig(paths["residuals"], dpi=160)
    plt.close(fig)
    return paths


def _run_metrics_2026(output_root: Path) -> dict:
    frame = _verified_phase18_predictions(output_root, "2026")
    reference_2025 = phase16._verified_predictions(ROOT, "2025")
    X = phase16._aligned_features("2026", _phase16_view(frame, "v2"), authorize_holdout=True)
    v2_summary = _model_metrics(frame, "v2")
    v11_summary = _model_metrics(frame, "v11")
    official = _official_comparison(frame, "v2", "2026")
    paired = _paired_model_set_comparison(frame)
    phase14 = phase16._phase14_comparison()
    reference_2025_metrics = _model_metrics(reference_2025)
    side_by_side = pd.DataFrame([
        {
            "model": model,
            "2024 Setup B MAE (s)": float(phase14.loc[model, "mae"]),
            "2025 exp2 MAE (s)": float(
                reference_2025_metrics.set_index("model").loc[model, "mae_s"]
            ),
            "2026 model-v2 MAE (s)": float(v2_summary.set_index("model").loc[model, "mae_s"]),
        }
        for model in phase16.MODEL_NAMES
    ])
    races = _phase18_race_metrics(frame, "v2")
    analysis = _phase18_analysis(frame, "v2", X)
    target_means = _phase18_mean_targets(frame, reference_2025)
    biases = pd.concat([
        v2_summary.assign(model_set="model-v2"),
        v11_summary.assign(model_set="model-v1.1"),
    ], ignore_index=True)[["model_set", "model", "bias_s"]]

    monaco_ids = {
        race_id for race_id in frame["race_id"].astype(str).unique()
        if "monaco" in race_id.lower()
    }
    if not monaco_ids:
        raise ValueError("No Monaco 2026 race_id was found in the scored predictions.")
    without_monaco, removed_monaco = _without_races(frame, monaco_ids)
    flagged_ids = _flagged_race_ids("2026")
    without_flagged, removed_flagged = _without_races(frame, flagged_ids) if flagged_ids else (
        frame.copy(), set()
    )
    sensitivity = {}
    for key, filtered, removed in (
        ("without_monaco", without_monaco, removed_monaco),
        ("without_flagged", without_flagged, removed_flagged),
    ):
        sensitivity[key] = {
            "removed_races": sorted(removed),
            "summary": _model_metrics(filtered, "v2"),
            "comparison": _official_comparison(filtered, "v2", "2026"),
        }

    figures = _write_phase18_figures(
        output_root,
        frame,
        v2_summary,
        v11_summary,
        races,
        analysis["calibration"],
    )
    return {
        "frame": frame,
        "v2_summary": v2_summary,
        "v11_summary": v11_summary,
        "official": official,
        "paired": paired,
        "side_by_side": side_by_side,
        "races": races,
        "analysis": analysis,
        "target_means": target_means,
        "biases": biases,
        "sensitivity": sensitivity,
        "figures": figures,
    }


def _write_phase18_report(output_root: Path, results: dict) -> Path:
    official = results["official"]
    paired = results["paired"]
    low, high = official["difference_ci"]
    paired_low, paired_high = paired["difference_ci"]
    v2 = results["v2_summary"]
    v11 = results["v11_summary"]
    analysis = results["analysis"]
    figures = results["figures"]
    metric_columns = [
        "rank", "model", "n", "mae_s", "mae_ci_low_s", "mae_ci_high_s",
        "rmse_s", "median_ae_s", "bias_s", "within_0_25", "within_0_5",
        "within_1_0", "prediction_sd_s", "actual_sd_s", "pearson_r",
    ]
    metric_labels = {
        "mae_s": "MAE (s/lap)",
        "mae_ci_low_s": "MAE CI low (s/lap)",
        "mae_ci_high_s": "MAE CI high (s/lap)",
        "rmse_s": "RMSE (s/lap)",
        "median_ae_s": "Median AE (s/lap)",
        "bias_s": "Mean bias (s/lap)",
        "within_0_25": "Share within 0.25 s/lap",
        "within_0_5": "Share within 0.5 s/lap",
        "within_1_0": "Share within 1.0 s/lap",
        "prediction_sd_s": "Prediction SD (s/lap)",
        "actual_sd_s": "Actual SD (s/lap)",
        "pearson_r": "Pearson r",
    }
    official_table = pd.DataFrame([
        {"model": "Huber ridge", "MAE (s/lap)": official["huber_mae"]},
        {"model": "B1", "MAE (s/lap)": official["b1_mae"]},
        {
            "model": "MAE(Huber) − MAE(B1)",
            "MAE (s/lap)": official["difference"],
        },
    ])
    v2_display = v2[metric_columns].rename(columns=metric_labels)
    v11_display = v11[metric_columns].rename(columns=metric_labels)
    race_display = results["races"].rename(columns={
        "Huber ridge_mae_s": "Huber MAE (s/lap)",
        "B1_mae_s": "B1 MAE (s/lap)",
        "E2 event LSTM_mae_s": "E2 MAE (s/lap)",
    })
    sections = [
        "# Phase 18: 2026 final test",
        "",
        "## Official result",
        "",
        f"**{official['verdict']}**",
        "",
        phase16._markdown_table(official_table),
        "",
        f"MAE difference 95% race-level bootstrap CI: [{low:.3f}, {high:.3f}] s/lap "
        f"(2,000 resamples, seed 0).",
        "",
        "## Secondary results",
        "",
        "### 1. All nine model-v2 models",
        "",
        phase16._markdown_table(v2_display),
        "",
        "Shares are fractions of events; bias is prediction minus actual. MAE CIs resample complete races.",
        "",
        "### 2. model-v1.1 on the same 2026 events",
        "",
        phase16._markdown_table(v11_display),
        "",
        f"Paired race-bootstrap CI for MAE(model-v2 Huber) − MAE(model-v1.1 Huber): "
        f"{paired['difference']:.3f} s/lap [{paired_low:.3f}, {paired_high:.3f}] "
        "(2,000 resamples, seed 0).",
        "",
        f"![Model comparison](figures/{figures['comparison'].name})",
        "",
        "### 3. Side-by-side MAE",
        "",
        phase16._markdown_table(results["side_by_side"]),
        "",
        "2024 values are Setup B; 2025 values are the committed Phase 16 exp2 predictions; 2026 values use model-v2.",
        "",
        "### 4. Per-race MAE",
        "",
        phase16._markdown_table(race_display),
        "",
        f"![Per-race MAE](figures/{figures['per_race'].name})",
        "",
        "### 5. Target level and model bias",
        "",
        phase16._markdown_table(results["target_means"]),
        "",
        phase16._markdown_table(results["biases"].rename(columns={
            "model_set": "Model set",
            "bias_s": "Mean bias (s/lap)",
        })),
        "",
        "### 6. Huber calibration and largest errors",
        "",
        phase16._markdown_table(analysis["calibration"]),
        "",
        f"![Huber calibration](figures/{figures['calibration'].name})",
        "",
        phase16._markdown_table(analysis["top_errors"].rename(columns={
            "actual_s": "Actual (s/lap)",
            "predicted_s": "Predicted (s/lap)",
            "absolute_error_s": "Absolute error (s/lap)",
            "data_based_guess": "Recorded context",
        })),
        "",
        "Context notes use recorded tyre, compound, pit-window and out-lap features only; they do not infer unrecorded causes.",
        "",
        "### 7. Race-time reading",
        "",
        f"Huber ridge MAE is {official['huber_mae']:.3f} s/lap. Across the two-lap target window, "
        f"that is approximately {2 * official['huber_mae']:.2f} s of time-gain error.",
        "",
        f"![Huber residual distribution](figures/{figures['residuals'].name})",
        "",
        '## Sensitivity, labelled "sensitivity, not the official result"',
        "",
    ]
    for key, title in (
        ("without_monaco", "Without Monaco"),
        ("without_flagged", "Without races flagged for a mandated stint limit or mandatory-stop rule"),
    ):
        cut = results["sensitivity"][key]
        cut_comparison = cut["comparison"]
        cut_low, cut_high = cut_comparison["difference_ci"]
        sections.extend([
            f"### {title}: sensitivity, not the official result",
            "",
            f"Removed race IDs: {', '.join(cut['removed_races']) or 'none present in common events'}.",
            "",
            f"Huber ridge MAE {cut_comparison['huber_mae']:.3f} s/lap; "
            f"B1 MAE {cut_comparison['b1_mae']:.3f} s/lap; "
            f"difference {cut_comparison['difference']:.3f} "
            f"[{cut_low:.3f}, {cut_high:.3f}] s/lap.",
            "",
            phase16._markdown_table(cut["summary"][[
                "rank", "model", "n", "mae_s", "mae_ci_low_s", "mae_ci_high_s",
            ]].rename(columns={
                "mae_s": "MAE (s/lap)",
                "mae_ci_low_s": "MAE CI low (s/lap)",
                "mae_ci_high_s": "MAE CI high (s/lap)",
            })),
            "",
        ])
    report_path = output_root / "reports" / "phase18_final_test.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(sections), encoding="utf-8")
    return report_path


def _run_metrics_mode(season_arg: str, output_arg: str | Path) -> int:
    season = str(season_arg)
    try:
        if season == "2025":
            frame = phase16._verified_predictions(ROOT, "2025")
            comparison = phase16._official_comparison(frame, "2025")
            print(comparison["verdict"])
            print(f"Huber ridge MAE: {comparison['huber_mae']:.3f} s/lap")
            print(f"B1 MAE: {comparison['b1_mae']:.3f} s/lap")
            low, high = comparison["difference_ci"]
            print(
                f"MAE difference 95% race-bootstrap CI: [{low:.3f}, {high:.3f}] s/lap"
            )
            return 0
        if season != "2026":
            raise ValueError("Phase 18 metrics accept the 2025 reference and 2026 final test.")
        output_root = phase16._resolve_output_root(output_arg)
        results = _run_metrics_2026(output_root)
        report_path = _write_phase18_report(output_root, results)
        print(results["official"]["verdict"])
        print(f"Wrote {report_path}")
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def load_final_training_inputs() -> dict:
    """Load only the pre-registered 2023-2025 training seasons."""
    inputs = {}
    for season in FINAL_TRAINING_SEASONS:
        if season not in {"2023", "2024", "2025"}:
            raise ValueError(f"Forbidden final-training season: {season}")
        print(f"Loading model-v2 training inputs for {season}.", flush=True)
        inputs[season] = {
            "event": load_event_features(season, common_only=True),
            "rollout": load_rollout(season, common_only=True),
            "sequence": load_seq_windows(season),
        }
    return inputs


def build_model_v2_definition() -> dict:
    """Copy the frozen model recipe without changing any fitted-model settings."""
    model = copy.deepcopy(phase15._read_json(phase15.FROZEN_PATH))
    if model.get("version") != "model-v1.1":
        raise ValueError("model-v2 must start from the frozen model-v1.1 recipe.")
    model["version"] = "model-v2"
    model["current_commit_hash"] = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT,
        text=True,
    ).strip()
    for entry in model["models"]:
        entry["exp2_retraining_recipe"] = (
            "Train on the 2023 + 2024 + 2025 common training sets with the "
            "D-019 frozen hyperparameters and seeds; use the last five 2025 "
            "races by date for early stopping where applicable."
        )
    return model


def _validate_final_artifacts(model: dict, model_dir: Path) -> dict:
    manifest = phase15.write_exp2_manifest(
        frozen_model=model,
        output_dir=model_dir,
        model_set_name="final",
    )
    expected_names = [entry["name"] for entry in model["models"]]
    if [entry["name"] for entry in manifest["models"]] != expected_names:
        raise AssertionError("model-v2 manifest does not contain all nine models in order.")
    for entry in manifest["models"]:
        directory = model_dir / phase15.EXP2_DIRECTORIES[entry["name"]]
        config_path = directory / "config.json"
        weights_path = directory / "weights.npz"
        if phase15._sha256(config_path) != entry["config_sha256"]:
            raise AssertionError(f"model-v2 config hash mismatch for {entry['name']}.")
        if phase15._sha256(weights_path) != entry["weights_sha256"]:
            raise AssertionError(f"model-v2 weights hash mismatch for {entry['name']}.")
    return manifest


def train_final_models() -> dict:
    """Train and freeze the D-019 model-v2 set without touching 2026."""
    if FINAL_MODELS.exists():
        raise FileExistsError(
            f"Refusing to overwrite the final model set: {FINAL_MODELS}"
        )
    model = build_model_v2_definition()
    inputs = load_final_training_inputs()
    temporary_root = Path(tempfile.mkdtemp(prefix="rebound-phase18-model-v2-"))
    temporary_models = temporary_root / "final"
    try:
        timings = phase15.train_model_set(
            inputs,
            model,
            training_seasons=FINAL_TRAINING_SEASONS,
            validation_season="2025",
            output_dir=temporary_models,
            model_set_name="final",
            times_path=temporary_root / "training_times.csv",
        )
        manifest = _validate_final_artifacts(model, temporary_models)
        FINAL_MODELS.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(temporary_models), str(FINAL_MODELS))
        print("model-v2 training summary:")
        for entry in manifest["models"]:
            name = entry["name"]
            config = phase15._read_json(
                FINAL_MODELS / phase15.EXP2_DIRECTORIES[name] / "config.json"
            )
            row_counts = config["preprocessing_fit_rows_by_season"]
            race_counts = {
                season: len(races)
                for season, races in config["training_races_by_season"].items()
            }
            epochs = config["best_epochs_by_seed"]
            print(
                f"{name}: races={race_counts}; fit_rows={row_counts}; "
                f"best_epochs={epochs or 'n/a'}; "
                f"training_time_s={config['training_time_seconds']:.3f}"
            )
        print(
            f"Trained {len(timings)} models; manifest version={manifest['version']}; "
            f"manifest={FINAL_MODELS / 'MANIFEST.json'}"
        )
        return manifest
    finally:
        shutil.rmtree(temporary_root, ignore_errors=True)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--train-final", action="store_true")
    modes.add_argument("--score-season")
    modes.add_argument("--metrics")
    parser.add_argument("--models")
    parser.add_argument("--output-dir", default=str(ROOT))
    args = parser.parse_args(argv)
    if args.models and not args.score_season:
        parser.error("--models is valid only with --score-season.")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.train_final:
        train_final_models()
        return 0
    if args.score_season is not None:
        return _run_score_mode(args.score_season, args.models, args.output_dir)
    if args.metrics is not None:
        return _run_metrics_mode(args.metrics, args.output_dir)
    raise AssertionError("Argument parser accepted no Phase 18 mode.")


if __name__ == "__main__":
    raise SystemExit(main())
