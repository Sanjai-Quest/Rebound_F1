"""Train model-v2 and provide the owner-run 2026 scoring utilities."""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

import experiments.run_phase15 as phase15
from src.data.loaders import load_event_features, load_rollout, load_seq_windows


ROOT = Path(__file__).resolve().parents[1]
FINAL_TRAINING_SEASONS = ("2023", "2024", "2025")
FINAL_MODELS = ROOT / "models" / "final"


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
    parser.add_argument("--train-final", action="store_true")
    args = parser.parse_args(argv)
    if not args.train_final:
        parser.error("Select --train-final.")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.train_final:
        train_final_models()


if __name__ == "__main__":
    main()
