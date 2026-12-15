import json
import subprocess

import experiments.run_phase15 as phase15
import numpy as np
import pandas as pd

from src.models.mlp import MLP
from src.models.ridge import HuberRidgeRegressor, RidgePreprocessor


EXPECTED_MODELS = {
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


def _model_v1_1_split_manifest():
    text = subprocess.check_output(
        ["git", "show", "model-v1.1:configs/split_manifest.json"],
        cwd=phase15.ROOT,
        text=True,
        encoding="utf-8",
    )
    return json.loads(text)


def test_frozen_model_lists_exact_d008_set_and_preserves_hyperparameters():
    frozen = json.loads(phase15.FROZEN_PATH.read_text(encoding="utf-8"))
    models = {model["name"]: model for model in frozen["models"]}

    assert {name: model["role"] for name, model in models.items()} == EXPECTED_MODELS
    assert frozen["headline_model"] == "Huber ridge"
    assert frozen["reference_model"] == "B1"
    assert frozen["version"] == "model-v1.1"

    proposal = json.loads(phase15.PROPOSAL_PATH.read_text(encoding="utf-8"))
    proposal_by_name = {model["name"]: model for model in proposal["models"]}
    setup_sources = {
        "E1 event ridge": "E1_event_ridge",
        "BL-E2": "BLE2",
    }
    for name, model in models.items():
        if name in proposal_by_name:
            assert model["hyperparameters"] == proposal_by_name[name]["hyperparameters"]
        else:
            source = json.loads(
                (phase15.SETUPB / setup_sources[name] / "config.json").read_text(
                    encoding="utf-8"
                )
            )
            assert model["hyperparameters"] == source["hyperparameters"]

    model_v1_1_split = _model_v1_1_split_manifest()
    assert frozen["split_rules"] == model_v1_1_split["rules"]
    assert all(model["setupB_saved_model"].startswith("models/setupB/") for model in models.values())


def test_current_split_rules_only_change_the_2026_line_from_model_v1_1():
    model_v1_1_split = _model_v1_1_split_manifest()
    current_split = json.loads(phase15.SPLIT_PATH.read_text(encoding="utf-8"))

    assert current_split["rules"][:-1] == model_v1_1_split["rules"][:-1]
    assert current_split["rules"][-1] == (
        "The owner-run authorized manifest stage populates the 2026 final split; "
        "agent access remains forbidden."
    )
    assert model_v1_1_split["rules"][-1] == (
        "The 2026 final split is represented as sealed and no 2026 race identifiers "
        "or data have been inspected."
    )


def test_breakdown_reading_reports_metric_extremes_not_display_order():
    import pandas as pd

    frame = pd.DataFrame([
        {"group": "displayed first", "n": 10, "huber_ridge_mae_s": 0.4},
        {"group": "displayed last", "n": 10, "huber_ridge_mae_s": 0.2},
    ])

    reading = phase15._breakdown_reading(frame)

    assert "largest group MAE here is displayed first" in reading
    assert "smallest reported group MAE is displayed last" in reading


def test_exp2_loader_guard_never_requests_2025_or_holdout(monkeypatch):
    observed = []
    for loader_name in ("load_event_features", "load_rollout", "load_seq_windows"):
        original = getattr(phase15, loader_name)

        def guarded(season, *args, _original=original, _name=loader_name, **kwargs):
            value = str(season).lower()
            if "2025" in value or "holdout" in value:
                raise AssertionError(f"{_name} attempted forbidden season {season}.")
            observed.append((_name, value))
            return _original(season, *args, **kwargs)

        monkeypatch.setattr(phase15, loader_name, guarded)

    inputs = phase15.load_exp2_inputs()

    assert list(inputs) == ["2023", "2024"]
    assert len(observed) == 6
    assert {season for _, season in observed} == {"2023", "2024"}


def test_exp2_preprocessors_can_fit_exact_combined_training_rows():
    X_2023 = pd.DataFrame({"pace_feature": [0.0, 2.0]})
    X_2024 = pd.DataFrame({"pace_feature": [100.0, 102.0]})
    X_combined = pd.concat([X_2023, X_2024], ignore_index=True)
    preprocessor = RidgePreprocessor().fit(X_combined)
    training_median = preprocessor.medians_["pace_feature"]
    training_mean = preprocessor.means_["pace_feature"]

    ridge = HuberRidgeRegressor(alpha=1.0, delta=0.5).fit(
        X_combined,
        np.array([0.0, 1.0, 2.0, 3.0]),
        preprocessor=preprocessor,
    )
    mlp = MLP(hidden_units=2, max_epochs=1, patience=1, seed=0).fit(
        X_combined,
        np.array([0.0, 1.0, 2.0, 3.0]),
        X_2024,
        np.array([2.0, 3.0]),
        preprocessor=preprocessor,
    )

    assert ridge.preprocessor is preprocessor
    assert mlp.preprocessor is preprocessor
    assert preprocessor.medians_["pace_feature"] == training_median == 51.0
    assert preprocessor.means_["pace_feature"] == training_mean == 51.0


def test_blend_component_names_resolve_to_exp2_models():
    for blend_name, expected_components in (
        ("BL-E2", ["HuberRidge", "E2_event_lstm"]),
        ("BL-RNN", ["HuberRidge", "RNN_V4_rollout"]),
    ):
        config = json.loads(
            (phase15.EXP2 / phase15.EXP2_DIRECTORIES[blend_name] / "config.json").read_text(
                encoding="utf-8"
            )
        )
        assert config["component_models"] == expected_components
        assert config["blend_weight"] == 0.5
        assert config["component_weights_paths"] == [
            f"models/exp2/{name}/weights.npz" for name in expected_components
        ]
        assert all(
            (phase15.EXP2 / component / "config.json").is_file()
            and (phase15.EXP2 / component / "weights.npz").is_file()
            for component in config["component_models"]
        )
        assert phase15.load_exp2_blend_components(blend_name).keys() == set(expected_components)


def test_exp2_manifest_hashes_match_model_files():
    manifest_path = phase15.EXP2 / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["version"] == "model-v1.1"
    assert {entry["name"] for entry in manifest["models"]} == set(EXPECTED_MODELS)
    for entry in manifest["models"]:
        directory = phase15.EXP2 / phase15.EXP2_DIRECTORIES[entry["name"]]
        assert phase15._sha256(directory / "weights.npz") == entry["weights_sha256"]
        assert phase15._sha256(directory / "config.json") == entry["config_sha256"]


def test_early_stopping_metadata_records_disjoint_races_and_seed_epochs():
    manifest = json.loads((phase15.EXP2 / "MANIFEST.json").read_text(encoding="utf-8"))
    expected_races = [
        "2024_united_states_grand_prix",
        "2024_mexico_city_grand_prix",
        "2024_las_vegas_grand_prix",
        "2024_qatar_grand_prix",
        "2024_abu_dhabi_grand_prix",
    ]
    for model_dir in ("MLP", "E2_event_lstm", "RNN_V4_rollout", "LSTM_V4_rollout"):
        config = json.loads(
            (phase15.EXP2 / model_dir / "config.json").read_text(encoding="utf-8")
        )
        assert config["early_stopping_races_2024"] == expected_races
        assert set(config["best_epochs_by_seed"]) == {"0", "1", "2", "3", "4"}
        training_races = set(config["training_races_by_season"]["2024"])
        assert training_races.isdisjoint(expected_races)
        assert set(config["preprocessing_fit_rows_by_season"]) == {"2023", "2024"}
