from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import experiments.run_phase16 as phase16
import experiments.run_phase18 as phase18


ROOT = Path(__file__).resolve().parents[1]


def _init_git_repo(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["git", "init", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(path), "config", "user.name", "Phase 18 tests"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(path), "config", "user.email", "phase18-tests@example.invalid"],
        check=True,
        capture_output=True,
        text=True,
    )
    readme = path / "README.txt"
    readme.write_text("test repository\n", encoding="utf-8")
    subprocess.run(
        ["git", "-C", str(path), "add", "README.txt"],
        check=True,
        capture_output=True,
        text=True,
    )
    subprocess.run(
        ["git", "-C", str(path), "commit", "-m", "Initialize test repository"],
        check=True,
        capture_output=True,
        text=True,
    )


def _synthetic_phase18_predictions(path: Path, correct_hash: bool) -> None:
    results = path / "results"
    results.mkdir(parents=True)
    values = {
        "event_id": ["2026_test_pit_10_11"],
        "race_id": ["2026_test_grand_prix"],
        "driver_id": ["DRV"],
        "target_pace_delta": [0.25],
    }
    for column in phase18.PHASE18_SCORE_COLUMNS:
        values[column] = [0.5]
    prediction_path = results / "phase18_predictions_2026.csv"
    prediction_path.write_text(pd.DataFrame(values).to_csv(index=False), encoding="utf-8")
    digest = hashlib.sha256(prediction_path.read_bytes()).hexdigest()
    if not correct_hash:
        digest = "0" * 64
    (results / "phase18_predictions_2026.sha256").write_text(
        f"{digest}  {prediction_path.name}\n",
        encoding="ascii",
    )


def test_score_2025_reproduces_phase16_predictions_and_refuses_a_second_run(
    tmp_path,
    capsys,
):
    reference = phase16._verified_predictions(ROOT, "2025")
    output_dir = tmp_path / "score-2025"
    command = [
        "--score-season",
        "2025",
        "--models",
        "models/exp2",
        "--output-dir",
        str(output_dir),
    ]

    assert phase18.main(command) == 0
    printed = capsys.readouterr().out
    assert "Structural summary for 2025" in printed
    assert "eligible events:" in printed
    assert "common events:" in printed
    actual = pd.read_csv(output_dir / "results" / "phase18_predictions_2025.csv")
    assert actual["event_id"].astype(str).tolist() == reference["event_id"].astype(str).tolist()
    np.testing.assert_array_equal(
        actual["target_pace_delta"].to_numpy(dtype=float),
        reference["target_pace_delta"].to_numpy(dtype=float),
    )
    for column in phase16.MODEL_COLUMNS:
        difference = np.max(
            np.abs(
                actual[f"v11_{column}"].to_numpy(dtype=float)
                - reference[column].to_numpy(dtype=float)
            )
        )
        assert difference < 1e-9, column

    assert phase18.main(command) == 1
    assert "Refusing to score again" in capsys.readouterr().err
    log = (output_dir / "reports" / "phase18_run_log.md").read_text(encoding="utf-8")
    assert "status=success" in log
    assert "status=failed" in log


@pytest.mark.parametrize(
    ("correct_hash", "message"),
    [
        (True, "not tracked and committed"),
        (False, "SHA-256 mismatch"),
    ],
)
def test_phase18_metrics_require_committed_predictions_and_matching_hash(
    tmp_path,
    correct_hash,
    message,
    capsys,
):
    repo = tmp_path / ("uncommitted" if correct_hash else "hash-mismatch")
    _init_git_repo(repo)
    _synthetic_phase18_predictions(repo, correct_hash)
    if not correct_hash:
        subprocess.run(
            ["git", "-C", str(repo), "add", "results"],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run(
            ["git", "-C", str(repo), "commit", "-m", "Add mismatched predictions"],
            check=True,
            capture_output=True,
            text=True,
        )

    assert phase18.main([
        "--metrics",
        "2026",
        "--output-dir",
        str(repo),
    ]) == 1
    assert message in capsys.readouterr().err


def test_phase18_metrics_reproduces_committed_2025_official_result(capsys):
    frame = phase16._verified_predictions(ROOT, "2025")
    result = phase16._official_comparison(frame, "2025")

    assert result["huber_mae"] == pytest.approx(0.522, abs=0.0005)
    assert result["b1_mae"] == pytest.approx(0.664, abs=0.0005)
    assert result["difference_ci"][0] == pytest.approx(-0.193, abs=0.0005)
    assert result["difference_ci"][1] == pytest.approx(-0.094, abs=0.0005)
    assert phase18.main(["--metrics", "2025"]) == 0
    printed = capsys.readouterr().out
    assert "Huber ridge MAE: 0.522" in printed
    assert "B1 MAE: 0.664" in printed
    assert result["verdict"] in printed


def test_phase18_sensitivity_filters_remove_exact_monaco_and_flagged_races():
    frame = phase16._verified_predictions(ROOT, "2025")
    race_ids = set(frame["race_id"].astype(str))
    monaco_ids = {race_id for race_id in race_ids if "monaco" in race_id.lower()}
    flagged_ids = phase18._flagged_race_ids("2025")
    assert monaco_ids
    assert flagged_ids

    without_monaco, removed_monaco = phase18._without_races(frame, monaco_ids)
    without_flagged, removed_flagged = phase18._without_races(frame, flagged_ids)

    assert removed_monaco == monaco_ids
    assert set(without_monaco["race_id"].astype(str)) == race_ids - monaco_ids
    assert removed_flagged == race_ids.intersection(flagged_ids)
    assert set(without_flagged["race_id"].astype(str)) == race_ids - flagged_ids


def test_2025_scoring_does_not_authorize_holdout(monkeypatch):
    observed = {}

    def fake_score(season, model_directory, authorize_holdout=False):
        observed.update({
            "season": str(season),
            "model_directory": Path(model_directory),
            "authorize_holdout": authorize_holdout,
        })
        return pd.DataFrame()

    monkeypatch.setattr(phase16, "score_season", fake_score)
    phase18.score_model_set("2025", "models/exp2")

    assert observed["season"] == "2025"
    assert observed["model_directory"] == ROOT / "models" / "exp2"
    assert observed["authorize_holdout"] is False


def test_phase18_report_uses_the_preregistered_section_order(tmp_path):
    models = list(phase16.MODEL_NAMES)
    summary = pd.DataFrame([
        {
            "rank": index,
            "model": model,
            "n": 12,
            "mae_s": 0.5,
            "mae_ci_low_s": 0.4,
            "mae_ci_high_s": 0.6,
            "rmse_s": 0.7,
            "median_ae_s": 0.3,
            "bias_s": 0.0,
            "within_0_25": 0.4,
            "within_0_5": 0.6,
            "within_1_0": 0.9,
            "prediction_sd_s": 0.3,
            "actual_sd_s": 0.5,
            "pearson_r": 0.4,
        }
        for index, model in enumerate(models, start=1)
    ])
    official = {
        "verdict": (
            "Huber ridge did not clearly beat B1 on 2026: "
            "the 95% CI of the MAE difference includes zero."
        ),
        "huber_mae": 0.5,
        "huber_ci": (0.4, 0.6),
        "b1_mae": 0.6,
        "b1_ci": (0.5, 0.7),
        "difference": -0.1,
        "difference_ci": (-0.2, 0.1),
    }
    sensitivity = {
        "removed_races": ["2026_example_grand_prix"],
        "summary": summary,
        "comparison": official,
    }
    results = {
        "official": official,
        "paired": {
            "difference": -0.02,
            "difference_ci": (-0.1, 0.05),
        },
        "v2_summary": summary,
        "v11_summary": summary,
        "side_by_side": pd.DataFrame([{"model": "Huber ridge", "2024": 0.5}]),
        "races": pd.DataFrame([{
            "race_id": "2026_example_grand_prix",
            "n": 12,
            "Huber ridge_mae_s": 0.5,
            "B1_mae_s": 0.6,
            "E2 event LSTM_mae_s": 0.7,
        }]),
        "target_means": pd.DataFrame([{"season": "2026", "mean target delta (s/lap)": 0.0}]),
        "biases": pd.DataFrame([{
            "model_set": "model-v2",
            "model": "Huber ridge",
            "bias_s": 0.0,
        }]),
        "analysis": {
            "calibration": pd.DataFrame([{
                "decile": 1,
                "n": 12,
                "mean_predicted_s": 0.2,
                "mean_actual_s": 0.3,
            }]),
            "top_errors": pd.DataFrame([{
                "race": "Example",
                "driver": "DRV",
                "laps": "10-11",
                "actual_s": 1.0,
                "predicted_s": 0.5,
                "absolute_error_s": 0.5,
                "data_based_guess": "Recorded features only.",
            }]),
        },
        "sensitivity": {
            "without_monaco": sensitivity,
            "without_flagged": sensitivity,
        },
        "figures": {
            name: tmp_path / f"phase18_{name}.png"
            for name in ("comparison", "per_race", "calibration", "residuals")
        },
    }

    report_path = phase18._write_phase18_report(tmp_path, results)
    report = report_path.read_text(encoding="utf-8")
    headings = [
        "## Official result",
        "### 1. All nine model-v2 models",
        "### 2. model-v1.1 on the same 2026 events",
        "### 3. Side-by-side MAE",
        "### 4. Per-race MAE",
        "### 5. Target level and model bias",
        "### 6. Huber calibration and largest errors",
        "### 7. Race-time reading",
        '## Sensitivity, labelled "sensitivity, not the official result"',
    ]
    positions = [report.index(heading) for heading in headings]
    assert positions == sorted(positions)
    assert official["verdict"] in report
