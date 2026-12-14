import json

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


def test_frozen_model_lists_exact_d008_set_and_preserves_hyperparameters():
    frozen = json.loads(phase15.FROZEN_PATH.read_text(encoding="utf-8"))
    models = {model["name"]: model for model in frozen["models"]}

    assert {name: model["role"] for name, model in models.items()} == EXPECTED_MODELS
    assert frozen["headline_model"] == "Huber ridge"
    assert frozen["reference_model"] == "B1"
    assert frozen["version"] == "model-v1"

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

    split_manifest = json.loads(phase15.SPLIT_PATH.read_text(encoding="utf-8"))
    assert frozen["split_rules"] == split_manifest["rules"]
    assert all(model["setupB_saved_model"].startswith("models/setupB/") for model in models.values())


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


def test_exp2_preprocessors_can_fit_2023_stats_before_combined_training():
    X_2023 = pd.DataFrame({"pace_feature": [0.0, 2.0]})
    X_2024 = pd.DataFrame({"pace_feature": [100.0, 102.0]})
    X_combined = pd.concat([X_2023, X_2024], ignore_index=True)
    preprocessor = RidgePreprocessor().fit(X_2023)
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
    assert preprocessor.medians_["pace_feature"] == training_median == 1.0
    assert preprocessor.means_["pace_feature"] == training_mean == 1.0
