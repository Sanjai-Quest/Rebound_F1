import numpy as np
import pytest

from experiments.run_phase16 import (
    FIT_CLASSES,
    MODEL_DIRECTORIES,
    PREDICTION_COLUMNS,
    no_fit_guard,
    score_season,
)
from src.models.lap_ridge import LapRidge
from src.models.lstm import LSTM
from src.models.mlp import MLP
from src.models.ridge import HuberRidgeRegressor, RidgePreprocessor, RidgeRegressor
from src.models.rnn import VanillaRNN
from src.models.rollout import CONTEXT_NAMES, STEP_NAMES
from src.models.seq_preprocess import SequencePreprocessor


def test_2024_scoring_runs_with_no_fit_guard():
    scored = score_season("2024", "models/setupB")

    assert len(scored) == 441
    assert set(PREDICTION_COLUMNS.values()).issubset(scored.columns)
    assert all(
        np.isfinite(scored[column].to_numpy(dtype=float)).all()
        for column in PREDICTION_COLUMNS.values()
    )
    assert len(MODEL_DIRECTORIES) == 9


def test_every_preprocessor_and_model_fit_raises_under_guard():
    instances = {
        RidgePreprocessor: RidgePreprocessor(),
        SequencePreprocessor: SequencePreprocessor(STEP_NAMES, CONTEXT_NAMES),
        RidgeRegressor: RidgeRegressor(),
        HuberRidgeRegressor: HuberRidgeRegressor(),
        LapRidge: LapRidge(),
        MLP: MLP(),
        VanillaRNN: VanillaRNN(),
        LSTM: LSTM(),
    }

    assert set(instances) == set(FIT_CLASSES)
    with no_fit_guard():
        for instance in instances.values():
            with pytest.raises(RuntimeError, match="Fitting is forbidden"):
                instance.fit()
