"""Data-only loading helpers for the REBOUND feature datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
MANIFEST_DIR = ROOT / "data" / "manifests"
SCHEMA_PATH = ROOT / "configs" / "feature_schema.json"
SPLIT_PATH = ROOT / "configs" / "split_manifest.json"
SUPPORTED_SEASONS = {"2023", "2024", "2025", "2026"}


def _season(season: str | int, authorize_holdout: bool) -> str:
    value = str(season)
    if value not in SUPPORTED_SEASONS:
        raise ValueError(f"Unsupported season: {value}")
    if value == "2026" and not authorize_holdout:
        raise PermissionError("2026 is sealed; pass authorize_holdout=True to unlock it.")
    return value


def _schema() -> dict[str, Any]:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _feature_names(schema: dict[str, Any], dataset: str) -> list[str]:
    return [
        column["name"]
        for column in schema["columns"]
        if column["dataset"] == dataset and column["group"] == "feature"
    ]


def _target_names(schema: dict[str, Any]) -> set[str]:
    return {
        column["name"]
        for column in schema["columns"]
        if column["group"] == "target"
    }


def _common_event_ids(season: str, exclude_mandated: bool = False) -> set[str]:
    suffix = "_no_qatar" if exclude_mandated else ""
    path = MANIFEST_DIR / f"common_eval_events_{season}{suffix}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Common evaluation manifest not found: {path}")
    return set(pd.read_csv(path, usecols=["event_id"])["event_id"].astype(str))


def load_event_features(
    season: str | int,
    common_only: bool = True,
    exclude_mandated: bool = False,
    authorize_holdout: bool = False,
) -> tuple[pd.DataFrame, pd.Series, pd.DataFrame]:
    """Return event inputs, target and metadata in schema-defined column order."""
    season_value = _season(season, authorize_holdout)
    schema = _schema()
    feature_columns = _feature_names(schema, "event")
    target_columns = _target_names(schema)
    target = "target_pace_delta"
    if target not in target_columns:
        raise ValueError("The schema does not declare target_pace_delta as a target.")
    metadata_columns = [
        column["name"]
        for column in schema["columns"]
        if column["dataset"] == "event" and column["group"] == "metadata"
    ]
    path = PROCESSED_DIR / f"rebound_features_{season_value}.csv"
    frame = pd.read_csv(path, usecols=list(dict.fromkeys(
        ["event_id", *feature_columns, target, *metadata_columns]
    )))
    if common_only:
        event_ids = _common_event_ids(season_value, exclude_mandated)
        frame = frame.loc[frame["event_id"].astype(str).isin(event_ids)]
    elif exclude_mandated and "mandated_stint_limit_laps" in frame:
        frame = frame.loc[pd.to_numeric(frame["mandated_stint_limit_laps"], errors="coerce").isna()]

    X = frame.loc[:, feature_columns].copy()
    if target_columns.intersection(X.columns):
        raise ValueError("Target column leaked into event feature matrix.")
    y = pd.to_numeric(frame[target], errors="coerce").rename(target)
    if common_only and y.isna().any():
        raise ValueError("The common evaluation manifest contains an event without a target.")
    meta = frame.loc[:, metadata_columns].copy()
    return X.reset_index(drop=True), y.reset_index(drop=True), meta.reset_index(drop=True)


def load_seq_windows(
    season: str | int,
    authorize_holdout: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load sequence feature arrays, labels and index metadata."""
    season_value = _season(season, authorize_holdout)
    schema = _schema()
    sequence = schema["sequence"]
    path = PROCESSED_DIR / f"seq_windows_{season_value}.npz"
    with np.load(path, allow_pickle=False) as data:
        step_names = data["step_feature_names"].astype(str).tolist()
        context_names = data["ctx_feature_names"].astype(str).tolist()
        if step_names != sequence["step_features"] or context_names != sequence["context_features"]:
            raise ValueError("Sequence npz feature-name order does not match the feature schema.")
        if _target_names(schema).intersection(step_names + context_names):
            raise ValueError("Target column leaked into sequence feature names.")
        X_seq = data["X_seq"].copy()
        X_ctx = data["X_ctx"].copy()
        y_delta = data["y_delta"].copy()
        y_lap_time = data["y_lap_time"].copy()
    index_df = pd.read_csv(PROCESSED_DIR / f"seq_windows_index_{season_value}.csv")
    return X_seq, X_ctx, y_delta, y_lap_time, index_df


def load_rollout(
    season: str | int,
    common_only: bool = True,
    authorize_holdout: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    """Load rollout inputs and aligned target arrays for included events."""
    season_value = _season(season, authorize_holdout)
    schema = _schema()
    rollout = schema["rollout"]
    path = PROCESSED_DIR / f"rebound_rollout_{season_value}.npz"
    index_df = pd.read_csv(PROCESSED_DIR / f"rebound_rollout_index_{season_value}.csv")
    included = index_df["included"].astype(str).str.lower().isin({"true", "1"})
    index_df = index_df.loc[included].copy()
    if common_only:
        index_df = index_df.loc[index_df["event_id"].astype(str).isin(_common_event_ids(season_value))]
    index_df = index_df.sort_values("array_index", kind="mergesort").reset_index(drop=True)
    array_indices = pd.to_numeric(index_df["array_index"], errors="raise").astype(int).to_numpy()
    with np.load(path, allow_pickle=False) as data:
        step_names = data["step_feature_names"].astype(str).tolist()
        context_names = data["ctx_feature_names"].astype(str).tolist()
        if step_names != schema["sequence"]["step_features"]:
            raise ValueError("Rollout history feature-name order does not match the schema.")
        if context_names != schema["sequence"]["context_features"]:
            raise ValueError("Rollout context feature-name order does not match the schema.")
        target_names = set(rollout["target_arrays"])
        if _target_names(schema).intersection(step_names + context_names):
            raise ValueError("Target column leaked into rollout feature names.")
        arrays = {
            name: data[name][array_indices].copy()
            for name in (
                "X_hist",
                "X_ctx_step1",
                "X_ctx_step2",
                "future_lap_1",
                "future_lap_2",
                "target_pace_delta",
            )
        }
        if not {"future_lap_1", "future_lap_2", "target_pace_delta"}.issubset(target_names):
            raise ValueError("The schema does not declare the rollout target arrays.")
    return (
        arrays["X_hist"],
        arrays["X_ctx_step1"],
        arrays["X_ctx_step2"],
        arrays["future_lap_1"],
        arrays["future_lap_2"],
        arrays["target_pace_delta"],
        index_df,
    )


def get_split(
    experiment: str,
    authorize_holdout: bool = False,
) -> dict[str, Any]:
    """Return season/race partitions from the checked-in split manifest."""
    manifest = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    if experiment == "cv_2023_by_race":
        return {"folds": manifest["cv_2023_by_race"]}
    if experiment not in manifest["experiments"]:
        raise KeyError(f"Unknown experiment: {experiment}")
    split = manifest["experiments"][experiment]
    if "2026" in split.get("evaluate", {}) and not authorize_holdout:
        raise PermissionError("exp3_final evaluates sealed 2026; pass authorize_holdout=True.")
    return split
