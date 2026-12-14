import numpy as np
import pandas as pd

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
from src.models.ridge import HuberRidgeRegressor
from src.models.rollout import CONTEXT_NAMES, STEP_NAMES
from src.models.rnn import VanillaRNN
from src.models.seq_preprocess import SequencePreprocessor


def test_event_models_and_baseline_round_trip(tmp_path):
    X = pd.DataFrame({
        "pace": np.linspace(80.0, 90.0, 12),
        "age": np.arange(12, dtype=float),
    })
    y = np.linspace(-1.0, 1.0, 12)
    X_eval = X.iloc[:4].copy()

    huber = HuberRidgeRegressor(alpha=2.0).fit(X, y)
    path = tmp_path / "huber"
    save_model(huber, huber.preprocessor, {"target": "delta"}, path)
    loaded_huber = load_model(path)
    np.testing.assert_array_equal(loaded_huber.predict(X_eval), huber.predict(X_eval))

    baseline = ConstantModel(float(np.median(y)))
    path = tmp_path / "baseline"
    save_model(baseline, None, {"target": "delta"}, path)
    np.testing.assert_array_equal(
        load_model(path).predict(X_eval),
        baseline.predict(X_eval),
    )


def test_lap_ridge_round_trip(tmp_path):
    rng = np.random.default_rng(14)
    X_seq = rng.normal(size=(8, 5, len(STEP_NAMES)))
    X_ctx = rng.normal(size=(8, 2 * len(CONTEXT_NAMES)))
    y = rng.normal(size=8)
    model = LapRidge(alpha=100.0).fit(X_seq, X_ctx, y)

    path = tmp_path / "event_ridge"
    save_model(model, None, {"target": "delta"}, path)
    loaded = load_model(path)
    np.testing.assert_array_equal(
        loaded.predict(X_seq, X_ctx),
        model.predict(X_seq, X_ctx),
    )


def test_weighted_blend_round_trip(tmp_path):
    model = WeightedBlendModel(0.7, 0.3)
    path = tmp_path / "blend"
    save_model(model, None, {"target": "delta"}, path)
    loaded = load_model(path)

    ridge = np.array([-1.0, 0.5])
    sequence = np.array([-0.5, 0.0])
    np.testing.assert_array_equal(
        loaded.predict(ridge, sequence),
        model.predict(ridge, sequence),
    )


def test_seed_ensemble_and_sequence_models_round_trip(tmp_path):
    rng = np.random.default_rng(15)
    event_X = pd.DataFrame(rng.normal(size=(10, 3)), columns=["a", "b", "c"])
    event_y = rng.normal(size=10)
    mlps = [
        MLP(hidden_units=4, max_epochs=3, patience=2, seed=seed).fit(
            event_X[:8],
            event_y[:8],
            event_X[8:],
            event_y[8:],
        )
        for seed in range(2)
    ]
    event_eval = event_X.iloc[8:]
    event_path = tmp_path / "mlp_ensemble"
    save_model(mlps, mlps[0].preprocessor, {"seeds": [0, 1]}, event_path)
    loaded_mlp = load_model(event_path)
    assert isinstance(loaded_mlp, AveragingEnsemble)
    np.testing.assert_array_equal(
        loaded_mlp.predict(event_eval),
        np.mean(np.vstack([model.predict(event_eval) for model in mlps]), axis=0),
    )

    X_seq = rng.normal(size=(10, 5, len(STEP_NAMES)))
    X_ctx = rng.normal(size=(10, len(CONTEXT_NAMES)))
    y_seq = rng.normal(size=10)
    preprocessor = SequencePreprocessor(STEP_NAMES, CONTEXT_NAMES).fit(
        X_seq[:8],
        X_ctx[:8],
    )
    for model_class, name in ((VanillaRNN, "rnn"), (LSTM, "lstm")):
        models = [
            model_class(
                hidden_units=3,
                batch_size=8,
                max_epochs=3,
                patience=2,
                seed=seed,
            ).fit(
                X_seq[:8],
                X_ctx[:8],
                y_seq[:8],
                X_seq[8:],
                X_ctx[8:],
                y_seq[8:],
                preprocessor=preprocessor,
            )
            for seed in range(2)
        ]
        path = tmp_path / name
        save_model(models, preprocessor, {"seeds": [0, 1]}, path)
        loaded = load_model(path)
        expected = np.mean(
            np.vstack([model.predict(X_seq[8:], X_ctx[8:]) for model in models]),
            axis=0,
        )
        np.testing.assert_array_equal(loaded.predict(X_seq[8:], X_ctx[8:]), expected)
