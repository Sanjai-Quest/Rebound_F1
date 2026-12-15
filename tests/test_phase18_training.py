from __future__ import annotations

import json
import re
from pathlib import Path

import experiments.run_phase15 as phase15
import experiments.run_phase18 as phase18
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_EARLY_STOPPING_RACES_2025 = [
    "2025_mexico_city_grand_prix",
    "2025_sao_paulo_grand_prix",
    "2025_las_vegas_grand_prix",
    "2025_qatar_grand_prix",
    "2025_abu_dhabi_grand_prix",
]


def _config(model_name: str, model_set: str) -> dict:
    path = (
        ROOT
        / "models"
        / model_set
        / phase15.EXP2_DIRECTORIES[model_name]
        / "config.json"
    )
    return json.loads(path.read_text(encoding="utf-8"))


def _canonical_hyperparameters(model_name: str, values: dict) -> dict:
    normalized = dict(values)
    if model_name == "B1":
        normalized["statistic"] = re.sub(
            r"^20\d{2}(?: \+ 20\d{2})* ",
            "",
            normalized["statistic"],
        )
    return normalized


def test_model_v2_hyperparameters_preserve_frozen_recipe() -> None:
    for model_name in phase15.MODEL_ROLES:
        original = _config(model_name, "exp2")
        final = _config(model_name, "final")
        assert _canonical_hyperparameters(
            model_name,
            final["hyperparameters"],
        ) == _canonical_hyperparameters(
            model_name,
            original["hyperparameters"],
        )
    assert _config("B1", "final")["hyperparameters"]["statistic"] == (
        "2023 + 2024 + 2025 common-set target median"
    )


def test_model_v2_manifest_hashes_cover_every_model_artifact() -> None:
    manifest = json.loads(
        (ROOT / "models" / "final" / "MANIFEST.json").read_text(encoding="utf-8")
    )
    assert manifest["version"] == "model-v2"
    assert [entry["name"] for entry in manifest["models"]] == list(phase15.MODEL_ROLES)
    for entry in manifest["models"]:
        directory = (
            ROOT
            / "models"
            / "final"
            / phase15.EXP2_DIRECTORIES[entry["name"]]
        )
        assert phase15._sha256(directory / "weights.npz") == entry["weights_sha256"]
        assert phase15._sha256(directory / "config.json") == entry["config_sha256"]


def test_model_v2_records_2025_stopping_split_and_final_blend_paths() -> None:
    early_stopped = {"MLP", "E2 event LSTM", "RNN V4 rollout", "LSTM V4 rollout"}
    for model_name in phase15.MODEL_ROLES:
        config = _config(model_name, "final")
        assert config["training_seasons"] == ["2023", "2024", "2025"]
        assert set(config["training_races_by_season"]) == {"2023", "2024", "2025"}
        if model_name in early_stopped:
            assert config["early_stopping_season"] == "2025"
            assert config["early_stopping_races"] == EXPECTED_EARLY_STOPPING_RACES_2025
            assert set(config["best_epochs_by_seed"]) == {"0", "1", "2", "3", "4"}
            assert set(config["preprocessing_fit_rows_by_season"]) == {
                "2023",
                "2024",
                "2025",
            }
            assert set(config["training_races_by_season"]["2025"]).isdisjoint(
                EXPECTED_EARLY_STOPPING_RACES_2025
            )
        if model_name in {"BL-E2", "BL-RNN"}:
            assert config["blend_weight"] == 0.5
            assert all(
                path.startswith("models/final/")
                for path in config["component_weights_paths"]
            )


def test_final_training_loader_requests_only_registered_training_seasons(
    monkeypatch,
) -> None:
    observed = []

    def fake_loader(name: str):
        def load(season: str, **_kwargs):
            if str(season) not in {"2023", "2024", "2025"}:
                raise AssertionError(f"Unexpected data access for season {season}.")
            observed.append((name, str(season)))
            return object()

        return load

    monkeypatch.setattr(phase18, "load_event_features", fake_loader("events"))
    monkeypatch.setattr(phase18, "load_rollout", fake_loader("rollout"))
    monkeypatch.setattr(phase18, "load_seq_windows", fake_loader("sequences"))

    inputs = phase18.load_final_training_inputs()

    assert list(inputs) == ["2023", "2024", "2025"]
    assert len(observed) == 9
    assert {season for _, season in observed} == {"2023", "2024", "2025"}


def test_final_training_mask_holds_out_only_the_last_five_2025_races() -> None:
    seasons = np.array(
        ["2023", "2024", "2025", "2025", "2025"],
        dtype=str,
    )
    races = np.array(
        [
            "2023_bahrain_grand_prix",
            "2024_bahrain_grand_prix",
            EXPECTED_EARLY_STOPPING_RACES_2025[0],
            "2025_bahrain_grand_prix",
            EXPECTED_EARLY_STOPPING_RACES_2025[-1],
        ],
        dtype=str,
    )
    train_mask, validation_mask = phase15._validation_mask(
        seasons,
        races,
        EXPECTED_EARLY_STOPPING_RACES_2025,
        training_seasons=("2023", "2024", "2025"),
        validation_season="2025",
    )
    assert train_mask.tolist() == [True, True, False, True, False]
    assert validation_mask.tolist() == [False, False, True, False, True]
