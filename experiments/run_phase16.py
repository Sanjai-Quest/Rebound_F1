"""Score the frozen nine-model set with saved preprocessing only."""

from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from typing import Iterator

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import load_event_features, load_rollout
from src.models.lap_ridge import LapRidge
from src.models.lstm import LSTM
from src.models.mlp import MLP
from src.models.persistence import AveragingEnsemble, load_model
from src.models.ridge import HuberRidgeRegressor, RidgePreprocessor, RidgeRegressor
from src.models.rnn import VanillaRNN
from src.models.rollout import CONTEXT_NAMES, STEP_NAMES, rollout
from src.models.seq_preprocess import SequencePreprocessor
from src.models.metrics import (
    mae,
    median_ae,
    paired_race_bootstrap_diff,
    race_bootstrap_ci,
    rmse,
)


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

MODEL_NAMES = tuple(MODEL_DIRECTORIES)
MODEL_COLUMNS = tuple(PREDICTION_COLUMNS.values())
SCORE_SEASONS = {"2023", "2024", "2025"}
METRIC_SEASONS = {"2024", "2025"}
BOOTSTRAP_REPETITIONS = 2000
BOOTSTRAP_SEED = 0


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
        model_set_name = model_root.name
        expected_dirs = [f"models/{model_set_name}/{name}" for name in names]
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


def score_season(
    season: str | int,
    model_directory: str | Path,
    authorize_holdout: bool = False,
) -> pd.DataFrame:
    """Load frozen weights, score common events, and return aligned model columns."""
    season_value = str(season)
    if season_value not in {"2023", "2024", "2025", "2026"}:
        raise ValueError(f"Unsupported Phase 16 scoring season: {season_value}")
    if season_value == "2026" and not authorize_holdout:
        raise PermissionError("2026 scoring requires explicit holdout authorization.")

    with no_fit_guard():
        model_root = Path(model_directory).resolve()
        X_event, target, metadata = load_event_features(
            season_value,
            common_only=True,
            authorize_holdout=authorize_holdout,
        )
        event_ids = metadata["event_id"].astype(str)
        X_hist, X_ctx1, X_ctx2, _, _, _, rollout_index = load_rollout(
            season_value,
            common_only=True,
            authorize_holdout=authorize_holdout,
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


def _processed_paths(season: str) -> list[Path]:
    processed = ROOT / "data" / "processed"
    manifests = ROOT / "data" / "manifests"
    rejected_name = (
        f"rejected_events_{season}.csv" if season == "2026" else "rejected_events.csv"
    )
    return [
        processed / f"canonical_laps_{season}.csv",
        processed / f"rebound_events_{season}.csv",
        processed / f"rebound_features_{season}.csv",
        processed / f"seq_windows_{season}.npz",
        processed / f"seq_windows_index_{season}.csv",
        processed / f"rebound_rollout_{season}.npz",
        processed / f"rebound_rollout_index_{season}.csv",
        processed / rejected_name,
        manifests / f"common_eval_events_{season}.csv",
    ]


def _validate_processed_schema(season: str) -> None:
    processed = ROOT / "data" / "processed"
    manifests = ROOT / "data" / "manifests"
    schema_files = (
        ("canonical_laps", processed / f"canonical_laps_{season}.csv"),
        ("rebound_events", processed / f"rebound_events_{season}.csv"),
        ("rebound_features", processed / f"rebound_features_{season}.csv"),
        ("seq_windows_index", processed / f"seq_windows_index_{season}.csv"),
        ("rebound_rollout_index", processed / f"rebound_rollout_index_{season}.csv"),
        ("common_eval_events", manifests / f"common_eval_events_{season}.csv"),
    )
    reference_seasons = [value for value in ("2023", "2024") if value != season]
    for stem, path in schema_files:
        columns = pd.read_csv(path, nrows=0).columns.tolist()
        for reference_season in reference_seasons:
            reference = path.with_name(f"{stem}_{reference_season}.csv")
            if not reference.is_file():
                raise FileNotFoundError(
                    f"Cannot verify {stem} schema because {reference} is missing."
                )
            reference_columns = pd.read_csv(reference, nrows=0).columns.tolist()
            if columns != reference_columns:
                raise ValueError(
                    f"{path.name} columns differ from {reference.name}: "
                    f"{columns} != {reference_columns}."
                )

    schema = json.loads((ROOT / "configs" / "feature_schema.json").read_text(encoding="utf-8"))
    with np.load(processed / f"seq_windows_{season}.npz", allow_pickle=False) as archive:
        step_names = archive["step_feature_names"].astype(str).tolist()
        context_names = archive["ctx_feature_names"].astype(str).tolist()
        if step_names != schema["sequence"]["step_features"]:
            raise ValueError(f"Sequence feature schema mismatch in {season}.")
        if context_names != schema["sequence"]["context_features"]:
            raise ValueError(f"Sequence context schema mismatch in {season}.")
        sequence_rows = int(archive["X_seq"].shape[0])
    index_rows = len(pd.read_csv(processed / f"seq_windows_index_{season}.csv"))
    if sequence_rows != index_rows:
        raise ValueError(
            f"Sequence array/index row mismatch for {season}: "
            f"{sequence_rows} != {index_rows}."
        )


def _truth_values(values: pd.Series) -> pd.Series:
    return values.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def _reason_summary(values: pd.Series) -> str:
    reasons = values.fillna("").astype(str).str.strip()
    reasons = reasons.loc[reasons.ne("")]
    if reasons.empty:
        return "reason not recorded"
    counts = reasons.value_counts().sort_index()
    return ", ".join(f"{reason} ({count})" for reason, count in counts.items())


def _dropped_race_reasons(season: str, all_races: set[str], common: pd.DataFrame) -> list[str]:
    processed = ROOT / "data" / "processed"
    common_races = set(common["race_id"].astype(str))
    missing_races = sorted(all_races - common_races)
    if not missing_races:
        return ["None."]

    eligible = pd.read_csv(
        processed / f"rebound_events_{season}.csv",
        usecols=["event_id", "race_id", "target_evaluable", "rejection_reason"],
    )
    eligible["target_evaluable"] = _truth_values(eligible["target_evaluable"])
    rollout = pd.read_csv(
        processed / f"rebound_rollout_index_{season}.csv",
        usecols=["event_id", "race_id", "included", "exclusion_reason"],
    )
    rollout["included"] = _truth_values(rollout["included"])
    rejected_name = (
        f"rejected_events_{season}.csv" if season == "2026" else "rejected_events.csv"
    )
    rejected = pd.read_csv(
        processed / rejected_name,
        usecols=["season", "race_id", "rejection_reason"],
    )
    rejected = rejected.loc[rejected["season"].astype(str).eq(season)]

    descriptions = []
    for race_id in missing_races:
        event_rows = eligible.loc[eligible["race_id"].astype(str).eq(race_id)]
        reason_parts = []
        if not event_rows.empty:
            unevaluable = event_rows.loc[~event_rows["target_evaluable"]]
            if not unevaluable.empty:
                reason_parts.append(
                    "target-unevaluable: "
                    + _reason_summary(unevaluable["rejection_reason"])
                )
            evaluable_ids = set(
                event_rows.loc[event_rows["target_evaluable"], "event_id"].astype(str)
            )
            rollout_rows = rollout.loc[
                rollout["event_id"].astype(str).isin(evaluable_ids)
            ]
            indexed_ids = set(rollout_rows["event_id"].astype(str))
            missing_rollouts = evaluable_ids - indexed_ids
            if missing_rollouts:
                reason_parts.append(
                    f"rollout index missing ({len(missing_rollouts)} event(s))"
                )
            excluded_rollouts = rollout_rows.loc[~rollout_rows["included"]]
            if not excluded_rollouts.empty:
                reason_parts.append(
                    "rollout-excluded: "
                    + _reason_summary(excluded_rollouts["exclusion_reason"])
                )
            if rollout_rows["included"].any():
                raise ValueError(
                    f"{race_id} has a target-evaluable, included event absent from "
                    f"the {season} common-evaluation manifest."
                )
        else:
            rejected_rows = rejected.loc[rejected["race_id"].astype(str).eq(race_id)]
            if not rejected_rows.empty:
                reason_parts.append(
                    "prediction-ineligible: "
                    + _reason_summary(rejected_rows["rejection_reason"])
                )
            else:
                reason_parts.append("no extracted pit-event candidate")
        descriptions.append(f"{race_id}: {'; '.join(reason_parts)}")
    return descriptions


def _structural_summary(season: str) -> tuple[str, int]:
    missing = [path for path in _processed_paths(season) if not path.is_file()]
    if missing:
        command = (
            f"python run_pipeline.py --stages normalize clean extract features "
            f"--seasons {season}"
        )
        if season == "2026":
            command += " --authorize-holdout"
        paths = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(
            f"Processed inputs are missing:\n{paths}\n"
            f"Create them with exactly: {command}"
        )

    _validate_processed_schema(season)
    processed = ROOT / "data" / "processed"
    canonical = pd.read_csv(
        processed / f"canonical_laps_{season}.csv",
        usecols=["race_id"],
    )
    all_races = set(canonical["race_id"].dropna().astype(str))
    common = pd.read_csv(
        ROOT / "data" / "manifests" / f"common_eval_events_{season}.csv",
        usecols=["event_id", "race_id"],
    )
    sequence_rows = len(
        pd.read_csv(
            processed / f"seq_windows_index_{season}.csv",
            usecols=["race_id"],
        )
    )
    dropped = _dropped_race_reasons(season, all_races, common)
    lines = [
        f"Structural summary for {season} (common-event definition):",
        f"  races: {len(all_races)}",
        f"  events: {len(common)}",
        f"  sequence rows: {sequence_rows}",
        "  races missing from the common event set:",
    ]
    lines.extend(f"    - {item}" for item in dropped)
    return "\n".join(lines), len(common)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _append_run_log(
    output_root: Path,
    timestamp: str,
    season: str,
    model_directory: str,
    status: str,
    detail: str,
) -> None:
    log_path = output_root / "reports" / "phase16_run_log.md"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8", newline="\n") as stream:
        if log_path.stat().st_size == 0:
            stream.write("# Phase 16 scoring run log\n\n")
        stream.write(
            f"- {timestamp} | season={season} | models={model_directory} | "
            f"status={status} | {detail.replace(chr(10), ' ')}\n"
        )


def _write_predictions_once(
    predictions: pd.DataFrame,
    output_root: Path,
    season: str,
) -> tuple[Path, Path, str]:
    results_dir = output_root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = results_dir / f"phase16_predictions_{season}.csv"
    checksum_path = results_dir / f"phase16_predictions_{season}.sha256"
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
        digest = _sha256_file(csv_temp)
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


def _resolve_output_root(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def _resolve_model_directory(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def _run_score_mode(season_arg: str, model_arg: str, output_arg: str | Path) -> int:
    season = str(season_arg)
    model_root = _resolve_model_directory(model_arg)
    output_root = _resolve_output_root(output_arg)
    timestamp = datetime.now(timezone.utc).isoformat()
    status = "failed"
    detail = "scoring did not complete"
    exit_code = 0
    try:
        if season not in SCORE_SEASONS:
            raise ValueError(
                f"Unsupported scoring season {season}; choose 2023, 2024, or 2025."
            )
        prediction_path = output_root / "results" / f"phase16_predictions_{season}.csv"
        checksum_path = output_root / "results" / f"phase16_predictions_{season}.sha256"
        if prediction_path.exists() or checksum_path.exists():
            raise FileExistsError(
                f"One-shot scoring output already exists: {prediction_path} "
                "or its checksum file. Refusing to score again."
            )
        summary, expected_events = _structural_summary(season)
        print(summary)
        predictions = score_season(season, model_root)
        if len(predictions) != expected_events:
            raise ValueError(
                f"Scored {len(predictions)} events but the common manifest contains "
                f"{expected_events}."
            )
        prediction_path, checksum_path, digest = _write_predictions_once(
            predictions,
            output_root,
            season,
        )
        print(f"Wrote {prediction_path}")
        print(f"Wrote {checksum_path}")
        print(f"SHA-256: {digest}")
        status = "success"
        detail = f"predictions={prediction_path}; sha256={digest}"
    except Exception as exc:
        exit_code = 1
        detail = f"error={type(exc).__name__}: {exc}"
        print(f"ERROR: {detail}", file=sys.stderr)
    try:
        _append_run_log(
            output_root,
            timestamp,
            season,
            str(model_root),
            status,
            detail,
        )
    except Exception as exc:
        exit_code = 1
        print(f"ERROR: unable to append Phase 16 run log: {exc}", file=sys.stderr)
    return exit_code


def _git_checked(args: list[str], cwd: Path) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=cwd,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise RuntimeError(f"Git verification failed: {detail.strip()}") from exc


def _require_committed_file(path: Path, repo_root: Path, label: str) -> None:
    try:
        relative = path.resolve().relative_to(repo_root.resolve()).as_posix()
    except ValueError as exc:
        raise RuntimeError(f"{label} is outside the Git worktree.") from exc
    try:
        _git_checked(["ls-files", "--error-unmatch", "--", relative], repo_root)
    except RuntimeError as exc:
        raise RuntimeError(f"{label} is not tracked and committed in Git.") from exc
    status = _git_checked(
        ["status", "--porcelain", "--untracked-files=all", "--", relative],
        repo_root,
    )
    if status.stdout.strip():
        raise RuntimeError(f"{label} has uncommitted changes.")


def _verified_predictions(output_root: Path, season: str) -> pd.DataFrame:
    results_dir = output_root / "results"
    prediction_path = results_dir / f"phase16_predictions_{season}.csv"
    checksum_path = results_dir / f"phase16_predictions_{season}.sha256"
    if not prediction_path.is_file():
        raise FileNotFoundError(f"Predictions file is missing: {prediction_path}")
    if not checksum_path.is_file():
        raise FileNotFoundError(f"Predictions checksum is missing: {checksum_path}")

    repo_result = _git_checked(["rev-parse", "--show-toplevel"], output_root)
    repo_root = Path(repo_result.stdout.strip()).resolve()
    _require_committed_file(prediction_path, repo_root, "Predictions file")
    _require_committed_file(checksum_path, repo_root, "Predictions checksum")

    checksum_fields = checksum_path.read_text(encoding="ascii").strip().split()
    if not checksum_fields or not re.fullmatch(r"[0-9a-fA-F]{64}", checksum_fields[0]):
        raise ValueError(f"Invalid SHA-256 file: {checksum_path}")
    actual_digest = _sha256_file(prediction_path)
    if checksum_fields[0].lower() != actual_digest.lower():
        raise ValueError(
            f"Predictions SHA-256 mismatch: recorded={checksum_fields[0]}, "
            f"actual={actual_digest}."
        )

    frame = pd.read_csv(prediction_path)
    expected_columns = [
        "event_id",
        "race_id",
        "driver_id",
        "target_pace_delta",
        *MODEL_COLUMNS,
    ]
    if frame.columns.tolist() != expected_columns:
        raise ValueError(
            f"Predictions columns differ from the Phase 16 schema: "
            f"{frame.columns.tolist()}."
        )
    if frame.empty or frame["event_id"].isna().any():
        raise ValueError("Predictions file is empty or has missing event IDs.")
    if frame["event_id"].astype(str).duplicated().any():
        raise ValueError("Predictions file contains duplicate event IDs.")
    numeric = frame.loc[:, ["target_pace_delta", *MODEL_COLUMNS]].to_numpy(dtype=float)
    if not np.isfinite(numeric).all():
        raise ValueError("Predictions file contains non-finite targets or predictions.")
    return frame


def _aligned_features(
    season: str,
    predictions: pd.DataFrame,
    authorize_holdout: bool = False,
) -> pd.DataFrame:
    X, _, metadata = load_event_features(
        season,
        common_only=True,
        authorize_holdout=authorize_holdout,
    )
    source_ids = metadata["event_id"].astype(str)
    expected_ids = predictions["event_id"].astype(str)
    if source_ids.duplicated().any() or set(source_ids) != set(expected_ids):
        raise ValueError("Predictions event IDs do not match the season's common set.")
    positions = pd.Index(source_ids).get_indexer(expected_ids)
    if (positions < 0).any():
        raise ValueError("Could not align feature rows to the committed predictions.")
    aligned_metadata = metadata.iloc[positions].reset_index(drop=True)
    for column in ("race_id", "driver_id"):
        if not aligned_metadata[column].astype(str).equals(
            predictions[column].astype(str).reset_index(drop=True)
        ):
            raise ValueError(f"Predictions {column} values do not match event metadata.")
    return X.iloc[positions].reset_index(drop=True)


def _verdict_sentence(
    low: float,
    high: float,
    season: str,
) -> str:
    if high < 0:
        result = "beat B1"
        detail = "the 95% CI of the MAE difference is entirely below zero."
    elif low > 0:
        result = "was worse than B1"
        detail = "the 95% CI of the MAE difference is entirely above zero."
    else:
        result = "did not clearly beat B1"
        detail = "the 95% CI of the MAE difference includes zero."
    return f"Huber ridge {result} on {season}: {detail}"


def _model_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    actual = frame["target_pace_delta"].to_numpy(dtype=float)
    races = frame["race_id"].astype(str).to_numpy()
    rows = []
    for name in MODEL_NAMES:
        predictions = frame[PREDICTION_COLUMNS[name]].to_numpy(dtype=float)
        ci_low, ci_high = race_bootstrap_ci(
            actual,
            predictions,
            races,
            n=BOOTSTRAP_REPETITIONS,
            seed=BOOTSTRAP_SEED,
        )
        rows.append({
            "model": name,
            "n": int(len(frame)),
            "mae_s": mae(actual, predictions),
            "mae_ci_low_s": ci_low,
            "mae_ci_high_s": ci_high,
            "rmse_s": rmse(actual, predictions),
            "median_ae_s": median_ae(actual, predictions),
            "bias_s": float(np.mean(predictions - actual)),
        })
    result = pd.DataFrame(rows).sort_values(
        ["mae_s", "model"],
        kind="mergesort",
    ).reset_index(drop=True)
    result.insert(0, "rank", np.arange(1, len(result) + 1))
    return result


def _official_comparison(frame: pd.DataFrame, season: str) -> dict:
    actual = frame["target_pace_delta"].to_numpy(dtype=float)
    races = frame["race_id"].astype(str).to_numpy()
    huber = frame[PREDICTION_COLUMNS["Huber ridge"]].to_numpy(dtype=float)
    baseline = frame[PREDICTION_COLUMNS["B1"]].to_numpy(dtype=float)
    mean_diff, low, high, _ = paired_race_bootstrap_diff(
        actual,
        huber,
        baseline,
        races,
        n=BOOTSTRAP_REPETITIONS,
        seed=BOOTSTRAP_SEED,
    )
    return {
        "huber_mae": mae(actual, huber),
        "huber_ci": race_bootstrap_ci(
            actual, huber, races, n=BOOTSTRAP_REPETITIONS, seed=BOOTSTRAP_SEED
        ),
        "b1_mae": mae(actual, baseline),
        "b1_ci": race_bootstrap_ci(
            actual, baseline, races, n=BOOTSTRAP_REPETITIONS, seed=BOOTSTRAP_SEED
        ),
        "difference": mean_diff,
        "difference_ci": (low, high),
        "verdict": _verdict_sentence(low, high, season),
    }


def _without_monaco(frame: pd.DataFrame) -> pd.DataFrame:
    mask = frame["race_id"].astype(str).str.contains("monaco", case=False, regex=False)
    return frame.loc[~mask].reset_index(drop=True)


def _race_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for race_id, group in frame.groupby("race_id", sort=True):
        actual = group["target_pace_delta"].to_numpy(dtype=float)
        row = {"race_id": str(race_id), "n": len(group)}
        for model in ("Huber ridge", "B1", "E2 event LSTM"):
            row[f"{model}_mae_s"] = mae(
                actual,
                group[PREDICTION_COLUMNS[model]].to_numpy(dtype=float),
            )
        rows.append(row)
    return pd.DataFrame(rows)


def _compound_label(value) -> str:
    if pd.isna(value):
        return "UNKNOWN"
    return {0: "SOFT", 1: "MEDIUM", 2: "HARD"}.get(
        int(round(float(value))),
        "UNKNOWN",
    )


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


def _circuit_label(race_id: str) -> str:
    parts = str(race_id).split("_", 1)
    return (parts[1] if len(parts) == 2 else str(race_id)).replace("_", " ").title()


def _error_breakdown(frame: pd.DataFrame, X: pd.DataFrame) -> pd.DataFrame:
    labels = {
        "compound_transition": [
            f"{_compound_label(old)}->{_compound_label(new)}"
            for old, new in zip(X["old_compound_ord"], X["new_compound_ord"])
        ],
        "circuit": [_circuit_label(race_id) for race_id in frame["race_id"]],
        "old_tyre_age": [_age_bin(value) for value in X["old_tyre_age"]],
        "pit_lap": [_pit_lap_bin(value) for value in X["pit_in_lap"]],
        "pit_window_yellow": [_yellow_group(value) for value in X["pit_window_yellow"]],
    }
    rows = []
    for dimension, groups in labels.items():
        working = pd.DataFrame({
            "group": groups,
            "target_pace_delta": frame["target_pace_delta"].to_numpy(dtype=float),
            "huber": frame[PREDICTION_COLUMNS["Huber ridge"]].to_numpy(dtype=float),
            "b1": frame[PREDICTION_COLUMNS["B1"]].to_numpy(dtype=float),
            "e2": frame[PREDICTION_COLUMNS["E2 event LSTM"]].to_numpy(dtype=float),
        })
        for group_name, subset in working.groupby("group", sort=False, dropna=False):
            actual = subset["target_pace_delta"].to_numpy(dtype=float)
            row = {
                "dimension": dimension,
                "group": str(group_name),
                "n": int(len(subset)),
            }
            for key, column in (
                ("huber_ridge", "huber"),
                ("B1", "b1"),
                ("E2_event_LSTM", "e2"),
            ):
                prediction = subset[column].to_numpy(dtype=float)
                residual = prediction - actual
                row[f"{key}_mae_s"] = mae(actual, prediction)
                row[f"{key}_bias_s"] = float(np.mean(residual))
            rows.append(row)
    return pd.DataFrame(rows)


def _markdown_table(frame: pd.DataFrame) -> str:
    def render(value) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            return f"{float(value):.3f}"
        return str(value).replace("|", "\\|").replace("\n", " ")

    columns = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(render(value) for value in row) + " |")
    return "\n".join(lines)


def _phase14_comparison() -> pd.DataFrame:
    path = ROOT / "results" / "phase14_comparison.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Phase 14 comparison table is missing: {path}")
    comparison = pd.read_csv(path)
    comparison = comparison.loc[
        comparison["scope"].eq("with_mandated_limit_races")
    ].copy()
    comparison = comparison.set_index("model")
    if not comparison.index.is_unique:
        raise ValueError("Phase 14 comparison table contains duplicate models")
    missing = sorted(set(MODEL_NAMES) - set(comparison.index.astype(str)))
    if missing:
        raise ValueError(f"Phase 14 comparison table is missing models: {missing}")
    return comparison


def _analysis_data(
    frame: pd.DataFrame,
    X: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    from experiments.run_phase15 import calibration_table, top_errors

    error_frame = frame.loc[
        :,
        [
            "event_id",
            "race_id",
            "driver_id",
            "target_pace_delta",
            PREDICTION_COLUMNS["Huber ridge"],
            PREDICTION_COLUMNS["B1"],
            PREDICTION_COLUMNS["E2 event LSTM"],
        ],
    ].rename(columns={
        "target_pace_delta": "actual",
        PREDICTION_COLUMNS["Huber ridge"]: "huber_prediction",
        PREDICTION_COLUMNS["B1"]: "b1_prediction",
        PREDICTION_COLUMNS["E2 event LSTM"]: "e2_prediction",
    })
    return {
        "breakdown": _error_breakdown(frame, X),
        "calibration": calibration_table(error_frame),
        "top_errors": top_errors(error_frame, X, count=10),
    }


def _breakdown_sections(breakdown: pd.DataFrame, heading_prefix: str = "####") -> list[str]:
    titles = {
        "compound_transition": "Compound transition",
        "circuit": "Circuit",
        "old_tyre_age": "Old tyre age",
        "pit_lap": "Pit-in lap",
        "pit_window_yellow": "Pit-window yellow",
    }
    columns = [
        "group",
        "n",
        "huber_ridge_mae_s",
        "huber_ridge_bias_s",
        "B1_mae_s",
        "B1_bias_s",
        "E2_event_LSTM_mae_s",
        "E2_event_LSTM_bias_s",
    ]
    display_names = {
        "huber_ridge_mae_s": "Huber MAE (s)",
        "huber_ridge_bias_s": "Huber bias (s)",
        "B1_mae_s": "B1 MAE (s)",
        "B1_bias_s": "B1 bias (s)",
        "E2_event_LSTM_mae_s": "E2 MAE (s)",
        "E2_event_LSTM_bias_s": "E2 bias (s)",
    }
    lines = []
    for dimension, title in titles.items():
        subset = breakdown.loc[breakdown["dimension"].eq(dimension)]
        ranked = subset.loc[subset["n"].ge(20)].sort_values(
            ["huber_ridge_mae_s", "group"],
            ascending=[False, True],
            kind="mergesort",
        )
        lines.extend([
            f"{heading_prefix} {title} (ranked groups, n ≥ 20)",
            "",
            _markdown_table(ranked[columns].rename(columns=display_names)),
            "",
        ])
    small = breakdown.loc[breakdown["n"].lt(20)].copy()
    small_columns = [
        "dimension",
        "group",
        "n",
        "huber_ridge_mae_s",
        "B1_mae_s",
        "E2_event_LSTM_mae_s",
    ]
    lines.extend([
        f"{heading_prefix} Groups with fewer than 20 events",
        "",
        "Shown descriptively, not ranked.",
        "",
        _markdown_table(small[small_columns].rename(columns={
            "huber_ridge_mae_s": "Huber MAE (s)",
            "B1_mae_s": "B1 MAE (s)",
            "E2_event_LSTM_mae_s": "E2 MAE (s)",
        })),
        "",
    ])
    return lines


def _write_metrics_figures(
    output_root: Path,
    season: str,
    summary: pd.DataFrame,
    phase14: pd.DataFrame,
    race_table: pd.DataFrame,
    calibration: pd.DataFrame,
    frame: pd.DataFrame,
) -> dict[str, Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure_dir = output_root / "reports" / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "comparison": figure_dir / "phase16_mae_comparison.png",
        "per_race": figure_dir / "phase16_per_race_mae.png",
        "calibration": figure_dir / "phase16_calibration.png",
        "residuals": figure_dir / "phase16_residuals.png",
    }

    names = list(MODEL_NAMES)
    old = phase14.loc[names]
    new = summary.set_index("model").loc[names]
    positions = np.arange(len(names), dtype=float)
    width = 0.36
    fig, axis = plt.subplots(figsize=(13, 6))
    for x, values, low, high, label, offset, color in (
        (
            positions - width / 2,
            old["mae"].to_numpy(dtype=float),
            old["mae_ci_low"].to_numpy(dtype=float),
            old["mae_ci_high"].to_numpy(dtype=float),
            "2024 Setup B",
            -width / 2,
            "#4c78a8",
        ),
        (
            positions + width / 2,
            new["mae_s"].to_numpy(dtype=float),
            new["mae_ci_low_s"].to_numpy(dtype=float),
            new["mae_ci_high_s"].to_numpy(dtype=float),
            f"{season} predictions",
            width / 2,
            "#f58518",
        ),
    ):
        errors = np.vstack([values - low, high - values])
        axis.bar(x, values, width=width, label=label, color=color)
        axis.errorbar(x, values, yerr=errors, fmt="none", ecolor="black", capsize=3)
    axis.set_xticks(positions, names, rotation=35, ha="right")
    axis.set_ylabel("MAE (s per lap)")
    axis.set_xlabel("Model")
    axis.set_title(f"2024 Setup B vs {season} MAE with race-bootstrap 95% CIs")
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
        [
            f"{_circuit_label(race_id)}\n(n={count})"
            for race_id, count in zip(race_table["race_id"], race_table["n"])
        ],
        rotation=70,
        ha="right",
    )
    axis.set_ylabel("MAE (s per lap)")
    axis.set_xlabel("Race")
    axis.set_title(f"Per-race MAE, {season}")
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
    lower = min(
        calibration["mean_predicted_s"].min(),
        calibration["mean_actual_s"].min(),
    )
    upper = max(
        calibration["mean_predicted_s"].max(),
        calibration["mean_actual_s"].max(),
    )
    axis.plot([lower, upper], [lower, upper], linestyle="--", color="gray", label="Ideal")
    for row in calibration.itertuples(index=False):
        axis.annotate(
            f"n={row.n}",
            (row.mean_predicted_s, row.mean_actual_s),
            xytext=(3, 4),
            textcoords="offset points",
            fontsize=7,
        )
    axis.set_xlabel("Mean predicted target delta (s)")
    axis.set_ylabel("Mean actual target delta (s)")
    axis.set_title(f"Huber ridge calibration by prediction decile ({season})")
    axis.legend()
    fig.tight_layout()
    fig.savefig(paths["calibration"], dpi=160)
    plt.close(fig)

    residual = (
        frame["target_pace_delta"].to_numpy(dtype=float)
        - frame[PREDICTION_COLUMNS["Huber ridge"]].to_numpy(dtype=float)
    )
    fig, axis = plt.subplots(figsize=(8, 5))
    axis.hist(residual, bins=30, color="#7b4e8b", alpha=0.85)
    axis.set_xlabel("Residual: actual − predicted (s per lap)")
    axis.set_ylabel("Event count")
    axis.set_title(f"Huber ridge residual distribution ({season})")
    fig.tight_layout()
    fig.savefig(paths["residuals"], dpi=160)
    plt.close(fig)
    return paths


def _write_metrics_report(
    output_root: Path,
    season: str,
    frame: pd.DataFrame,
    X: pd.DataFrame,
    summary: pd.DataFrame,
    comparison: dict,
    phase14: pd.DataFrame,
    side_by_side: pd.DataFrame,
    races: pd.DataFrame,
    analysis: dict[str, pd.DataFrame],
    sensitivity: dict,
) -> Path:
    figures = _write_metrics_figures(
        output_root,
        season,
        summary,
        phase14,
        races,
        analysis["calibration"],
        frame,
    )
    low, high = comparison["difference_ci"]
    official_table = pd.DataFrame([
        {
            "model": "Huber ridge",
            "MAE (s)": comparison["huber_mae"],
            "95% race-bootstrap CI (s)": (
                f"[{comparison['huber_ci'][0]:.3f}, {comparison['huber_ci'][1]:.3f}]"
            ),
        },
        {
            "model": "B1",
            "MAE (s)": comparison["b1_mae"],
            "95% race-bootstrap CI (s)": (
                f"[{comparison['b1_ci'][0]:.3f}, {comparison['b1_ci'][1]:.3f}]"
            ),
        },
        {
            "model": "MAE(Huber) − MAE(B1)",
            "MAE (s)": comparison["difference"],
            "95% race-bootstrap CI (s)": f"[{low:.3f}, {high:.3f}]",
        },
    ])
    model_display = summary[[
        "rank", "model", "n", "mae_s", "mae_ci_low_s", "mae_ci_high_s",
        "rmse_s", "median_ae_s", "bias_s",
    ]].rename(columns={
        "mae_s": "MAE (s)",
        "mae_ci_low_s": "MAE CI low (s)",
        "mae_ci_high_s": "MAE CI high (s)",
        "rmse_s": "RMSE (s)",
        "median_ae_s": "Median AE (s)",
        "bias_s": "Bias (s)",
    })
    race_display = races.rename(columns={
        "race_id": "race_id",
        "Huber ridge_mae_s": "Huber MAE (s)",
        "B1_mae_s": "B1 MAE (s)",
        "E2 event LSTM_mae_s": "E2 MAE (s)",
    })
    sensitivity_metrics = sensitivity["summary"][[
        "rank", "model", "n", "mae_s", "mae_ci_low_s", "mae_ci_high_s",
        "rmse_s", "median_ae_s", "bias_s",
    ]].rename(columns={
        "mae_s": "MAE (s)",
        "mae_ci_low_s": "MAE CI low (s)",
        "mae_ci_high_s": "MAE CI high (s)",
        "rmse_s": "RMSE (s)",
        "median_ae_s": "Median AE (s)",
        "bias_s": "Bias (s)",
    })
    sensitivity_diff = sensitivity["comparison"]

    lines = [
        f"# Phase 16: {season} backtest metrics",
        "",
        "## Official result",
        "",
        f"**{comparison['verdict']}**",
        "",
        _markdown_table(official_table),
        "",
        f"All CIs use {BOOTSTRAP_REPETITIONS:,} race-level bootstrap repetitions with seed {BOOTSTRAP_SEED}.",
        "",
        "## Secondary results",
        "",
        "### Nine-model metrics",
        "",
        _markdown_table(model_display),
        "",
        "MAE confidence intervals resample complete races. Median AE and bias are seconds per lap; positive bias means predictions exceed actual target deltas.",
        "",
        "### 2024 Setup B vs current season",
        "",
        _markdown_table(side_by_side),
        "",
        f"![2024 and {season} MAE with confidence intervals](figures/{figures['comparison'].name})",
        "",
        "### Per-race MAE",
        "",
        _markdown_table(race_display),
        "",
        f"![Per-race MAE](figures/{figures['per_race'].name})",
        "",
        "### Error breakdowns",
        "",
    ]
    lines.extend(_breakdown_sections(analysis["breakdown"]))
    lines.extend([
        "### Huber calibration by prediction decile",
        "",
        _markdown_table(analysis["calibration"]),
        "",
        f"![Calibration by prediction decile](figures/{figures['calibration'].name})",
        "",
        "Both calibration axes are target delta in seconds; deciles are ordered by predicted value.",
        "",
        "### Ten largest Huber errors",
        "",
        _markdown_table(analysis["top_errors"].rename(columns={
            "actual_s": "actual (s)",
            "predicted_s": "predicted (s)",
            "absolute_error_s": "absolute error (s)",
            "data_based_guess": "recorded context",
        })),
        "",
        "Context notes use recorded tyre, compound, pit-window and out-lap features only; they do not infer unrecorded causes.",
        "",
        f"![Huber ridge residual distribution](figures/{figures['residuals'].name})",
        "",
        f"Huber ridge MAE is {comparison['huber_mae']:.3f} s per lap. Since the target averages two post-stop laps, this corresponds to approximately {2 * comparison['huber_mae']:.2f} s of two-lap time-gain error on average.",
        "",
        "## Sensitivity, not the official result",
        "",
        f"Every row below excludes Monaco and is a sensitivity analysis, not the official result. Huber-minus-B1 MAE difference is {sensitivity_diff['difference']:.3f} s with 95% race-bootstrap CI [{sensitivity_diff['difference_ci'][0]:.3f}, {sensitivity_diff['difference_ci'][1]:.3f}] s.",
        "",
        _markdown_table(sensitivity_metrics),
        "",
        f"Two-lap time-gain reading: {2 * sensitivity_diff['huber_mae']:.2f} s mean Huber error after excluding Monaco.",
        "",
        "### Sensitivity per-race MAE",
        "",
        _markdown_table(sensitivity["races"].rename(columns={
            "Huber ridge_mae_s": "Huber MAE (s)",
            "B1_mae_s": "B1 MAE (s)",
            "E2 event LSTM_mae_s": "E2 MAE (s)",
        })),
        "",
        "### Sensitivity error breakdowns",
        "",
    ])
    lines.extend(_breakdown_sections(sensitivity["analysis"]["breakdown"]))
    lines.extend([
        "### Sensitivity calibration and largest errors",
        "",
        _markdown_table(sensitivity["analysis"]["calibration"]),
        "",
        _markdown_table(sensitivity["analysis"]["top_errors"].rename(columns={
            "actual_s": "actual (s)",
            "predicted_s": "predicted (s)",
            "absolute_error_s": "absolute error (s)",
            "data_based_guess": "recorded context",
        })),
        "",
        "## Reference-pace check",
        "",
        "Step 1 passed on 2023/2024: no in-lap, out-lap, lap 1, SC/VSC, or red-flag lap entered the three-lap feature or target reference across 928 eligible events. Mean and maximum absolute recomputation differences were 2.71e-15 s and 1.42e-14 s. See [the full reference-pace report](phase16_reference_pace_check.md).",
        "",
    ])
    report_path = output_root / "reports" / "phase16_backtest.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def _run_metrics_mode(season_arg: str, output_arg: str | Path) -> int:
    season = str(season_arg)
    try:
        if season not in METRIC_SEASONS:
            raise ValueError("Metrics are supported for 2024 validation and 2025 backtesting only.")
        output_root = _resolve_output_root(output_arg)
        frame = _verified_predictions(output_root, season)
        X = _aligned_features(season, frame)
        summary = _model_metrics(frame)
        comparison = _official_comparison(frame, season)
        phase14 = _phase14_comparison()
        current_metrics = summary.set_index("model")
        side_by_side = pd.DataFrame([
            {
                "model": model,
                "2024 Setup B MAE (s)": float(phase14.loc[model, "mae"]),
                f"{season} exp2 MAE (s)": float(current_metrics.loc[model, "mae_s"]),
                "change (s)": float(current_metrics.loc[model, "mae_s"] - phase14.loc[model, "mae"]),
            }
            for model in MODEL_NAMES
        ])
        races = _race_metrics(frame)
        analysis = _analysis_data(frame, X)

        monaco_mask = frame["race_id"].astype(str).str.contains(
            "monaco",
            case=False,
            regex=False,
        )
        if not monaco_mask.any():
            raise ValueError(f"No Monaco rows were found in the {season} predictions.")
        without_monaco = frame.loc[~monaco_mask].reset_index(drop=True)
        X_without_monaco = X.loc[~monaco_mask.to_numpy()].reset_index(drop=True)
        sensitivity = {
            "summary": _model_metrics(without_monaco),
            "comparison": _official_comparison(without_monaco, season),
            "races": _race_metrics(without_monaco),
            "analysis": _analysis_data(without_monaco, X_without_monaco),
        }
        report_path = _write_metrics_report(
            output_root,
            season,
            frame,
            X,
            summary,
            comparison,
            phase14,
            side_by_side,
            races,
            analysis,
            sensitivity,
        )
        print(comparison["verdict"])
        print(f"Huber ridge MAE: {comparison['huber_mae']:.6f} s")
        print(f"B1 MAE: {comparison['b1_mae']:.6f} s")
        print(f"MAE difference 95% race-bootstrap CI: {comparison['difference_ci']}")
        print(f"Wrote {report_path}")
        return 0
    except Exception as exc:
        print(f"ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the one-shot Phase 16 scorer and metrics.")
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--score-season", metavar="SEASON")
    modes.add_argument("--metrics", metavar="SEASON")
    parser.add_argument("--models", metavar="DIR")
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    args = parser.parse_args(argv)
    if args.score_season:
        if not args.models:
            parser.error("--models DIR is required with --score-season.")
        return _run_score_mode(args.score_season, args.models, args.output_dir)
    if args.models:
        parser.error("--models is only valid with --score-season.")
    return _run_metrics_mode(args.metrics, args.output_dir)


if __name__ == "__main__":
    raise SystemExit(main())
