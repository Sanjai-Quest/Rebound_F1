import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from experiments import run_phase16
from experiments.run_phase16 import (
    FIT_CLASSES,
    MODEL_DIRECTORIES,
    PREDICTION_COLUMNS,
    _without_monaco,
    main,
    no_fit_guard,
    score_season,
)
from src.models.lap_ridge import LapRidge
from src.models.lstm import LSTM
from src.models.mlp import MLP
from src.models.persistence import AveragingEnsemble
from src.models.ridge import HuberRidgeRegressor, RidgePreprocessor, RidgeRegressor
from src.models.rnn import VanillaRNN
from src.models.rollout import CONTEXT_NAMES, STEP_NAMES
from src.models.seq_preprocess import SequencePreprocessor


@pytest.mark.parametrize("model_directory", ["models/setupB", "models/exp2"])
def test_2024_scoring_runs_with_no_fit_guard(model_directory):
    scored = score_season("2024", model_directory)

    assert len(scored) == 441
    assert set(PREDICTION_COLUMNS.values()).issubset(scored.columns)
    assert all(
        np.isfinite(scored[column].to_numpy(dtype=float)).all()
        for column in PREDICTION_COLUMNS.values()
    )
    assert len(MODEL_DIRECTORIES) == 9


def test_2024_strict_reproduction_and_blend_checks():
    scored = score_season("2024", "models/setupB")
    phase13 = pd.read_csv("results/phase13_predictions_setupB.csv")
    phase13["event_id"] = phase13["event_id"].astype(str)
    scored["event_id"] = scored["event_id"].astype(str)
    aligned = scored.merge(
        phase13[["event_id"] + [
            PREDICTION_COLUMNS[name]
            for name in PREDICTION_COLUMNS
            if name not in {"BL-E2", "BL-RNN"}
        ]],
        on="event_id",
        how="inner",
        validate="one_to_one",
        suffixes=("", "_phase13"),
    )
    assert len(aligned) == len(scored) == len(phase13)

    for model_name, column in PREDICTION_COLUMNS.items():
        if model_name in {"BL-E2", "BL-RNN"}:
            continue
        expected = aligned[f"{column}_phase13"].to_numpy(dtype=float)
        actual = aligned[column].to_numpy(dtype=float)
        assert np.max(np.abs(actual - expected)) < 1e-9, model_name

    components = {
        "BL-E2": "event_sequence_lstm",
        "BL-RNN": "rnn_variant",
    }
    phase14 = pd.read_csv("results/phase14_blends.csv")
    for blend_name, component_column in components.items():
        expected = (
            0.5 * scored["huber_ridge"].to_numpy(dtype=float)
            + 0.5 * scored[component_column].to_numpy(dtype=float)
        )
        actual = scored[PREDICTION_COLUMNS[blend_name]].to_numpy(dtype=float)
        assert np.max(np.abs(actual - expected)) < 1e-12, blend_name

        reported_rows = phase14.loc[
            (phase14["blend"] == blend_name) & phase14["chosen_weight"]
        ]
        assert len(reported_rows) == 1
        actual_mae = np.mean(
            np.abs(scored["target_pace_delta"].to_numpy(dtype=float) - actual)
        )
        reported_mae = float(reported_rows.iloc[0]["mae_2024"])
        assert round(actual_mae, 6) == round(reported_mae, 6), blend_name


@pytest.mark.parametrize("model_name", ["RNN V4 rollout", "LSTM V4 rollout"])
def test_recurrent_rollout_receives_individual_ensemble_members(
    monkeypatch,
    model_name,
):
    members = [object(), object()]
    ensemble = AveragingEnsemble(members)
    member_predictions = {
        members[0]: np.array([1.0, 3.0]),
        members[1]: np.array([5.0, 7.0]),
    }
    received = []

    def fake_rollout(model, *args, **kwargs):
        assert model is not ensemble, "rollout received the whole ensemble"
        received.append(model)
        return member_predictions[model]

    monkeypatch.setattr(run_phase16, "rollout", fake_rollout)
    predictions = run_phase16._predict_named_model(
        model_name,
        ensemble,
        pd.DataFrame(),
        np.empty((0, 5, 15)),
        np.empty((0, 20)),
        np.empty((0, 10)),
        np.empty((0, 10)),
    )

    assert received == members
    np.testing.assert_array_equal(predictions, np.array([3.0, 5.0]))


def _init_git_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(path), "config", "user.name", "Phase 16 tests"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(path), "config", "user.email", "phase16-tests@example.invalid"],
        check=True,
        capture_output=True,
        text=True,
    )


def _score_cli(output_dir: Path) -> list[str]:
    return [
        "--score-season",
        "2024",
        "--models",
        "models/setupB",
        "--output-dir",
        str(output_dir),
    ]


def _commit_prediction_files(output_dir: Path) -> None:
    subprocess.run(
        [
            "git",
            "-C",
            str(output_dir),
            "add",
            "results/phase16_predictions_2024.csv",
            "results/phase16_predictions_2024.sha256",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(output_dir), "commit", "-m", "Commit 2024 test predictions"],
        check=True,
        capture_output=True,
        text=True,
    )


def test_score_cli_writes_hash_and_refuses_a_second_run(tmp_path, capsys):
    output_dir = tmp_path / "score-output"
    assert main(_score_cli(output_dir)) == 0
    printed = capsys.readouterr()
    assert "Structural summary for 2024" in printed.out
    prediction_path = output_dir / "results" / "phase16_predictions_2024.csv"
    checksum_path = output_dir / "results" / "phase16_predictions_2024.sha256"
    digest = hashlib.sha256(prediction_path.read_bytes()).hexdigest()
    assert checksum_path.read_text(encoding="ascii").startswith(digest)
    written = pd.read_csv(prediction_path)
    assert written.columns.tolist() == [
        "event_id",
        "race_id",
        "driver_id",
        "target_pace_delta",
        *PREDICTION_COLUMNS.values(),
    ]

    assert main(_score_cli(output_dir)) == 1
    failed = capsys.readouterr()
    assert "Refusing to score again" in failed.err
    run_log = (output_dir / "reports" / "phase16_run_log.md").read_text(encoding="utf-8")
    assert "status=success" in run_log
    assert "status=failed" in run_log


def test_metrics_refuses_uncommitted_predictions_and_hash_mismatch(tmp_path, capsys):
    uncommitted_dir = tmp_path / "uncommitted"
    _init_git_repo(uncommitted_dir)
    assert main(_score_cli(uncommitted_dir)) == 0
    assert main(["--metrics", "2024", "--output-dir", str(uncommitted_dir)]) == 1
    assert "not tracked and committed" in capsys.readouterr().err

    mismatch_dir = tmp_path / "mismatched"
    _init_git_repo(mismatch_dir)
    assert main(_score_cli(mismatch_dir)) == 0
    checksum_path = mismatch_dir / "results" / "phase16_predictions_2024.sha256"
    checksum_path.write_text(f"{'0' * 64}  phase16_predictions_2024.csv\n", encoding="ascii")
    _commit_prediction_files(mismatch_dir)
    assert main(["--metrics", "2024", "--output-dir", str(mismatch_dir)]) == 1
    assert "SHA-256 mismatch" in capsys.readouterr().err


def test_metrics_cli_reports_2024_setupb_metrics_in_temp_output(tmp_path, capsys):
    output_dir = tmp_path / "metrics-output"
    _init_git_repo(output_dir)
    assert main(_score_cli(output_dir)) == 0
    _commit_prediction_files(output_dir)

    assert main(["--metrics", "2024", "--output-dir", str(output_dir)]) == 0
    printed = capsys.readouterr().out
    assert "Huber ridge MAE: 0.518" in printed
    assert any(
        sentence in printed
        for sentence in (
            "Huber ridge beat B1 on 2024: the 95% CI of the MAE difference is entirely below zero.",
            "Huber ridge did not clearly beat B1 on 2024: the 95% CI of the MAE difference includes zero.",
            "Huber ridge was worse than B1 on 2024: the 95% CI of the MAE difference is entirely above zero.",
        )
    )
    report = (output_dir / "reports" / "phase16_backtest.md").read_text(encoding="utf-8")
    assert "## Official result" in report
    assert "## Sensitivity, not the official result" in report
    assert len(list((output_dir / "reports" / "figures").glob("phase16_*.png"))) == 4


def test_monaco_filter_removes_exactly_monaco_2024_rows():
    scored = score_season("2024", "models/setupB")
    monaco = scored["race_id"].astype(str).str.contains("monaco", case=False, regex=False)
    filtered = _without_monaco(scored)

    assert len(scored) - len(filtered) == int(monaco.sum())
    assert set(filtered["event_id"]) == set(scored.loc[~monaco, "event_id"])
    assert not filtered["race_id"].astype(str).str.contains(
        "monaco",
        case=False,
        regex=False,
    ).any()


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
