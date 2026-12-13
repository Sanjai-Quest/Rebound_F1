"""Run the Phase 09 baseline experiments."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.loaders import get_split, load_event_features
from src.models.baselines import (
    b0_zero,
    b1_median,
    b2_transition,
    b3_circuit_prior,
    b4_race_context,
)
from src.models.metrics import (
    mae,
    median_ae,
    race_bootstrap_ci,
    rmse,
    within,
)

RESULTS = ROOT / "results"
REPORT = ROOT / "reports" / "phase09_baselines.md"

BASELINES = {
    "B0_zero": b0_zero,
    "B1_median": b1_median,
    "B2_transition": b2_transition,
    "B3_circuit_prior": b3_circuit_prior,
    "B4_race_context": b4_race_context,
}


def _frame(season: str, exclude_mandated: bool) -> pd.DataFrame:
    X, y, meta = load_event_features(
        season,
        common_only=True,
        exclude_mandated=exclude_mandated,
    )
    frame = X.copy()
    for column in meta.columns:
        frame[column] = meta[column].to_numpy()
    frame["target_pace_delta"] = y.to_numpy()
    return frame


def _filter_races(frame: pd.DataFrame, season: str, race_ids: list[str]) -> pd.DataFrame:
    race_column = "race_id"
    return frame.loc[
        frame[race_column].astype(str).isin({str(race) for race in race_ids})
    ].copy()


def _metrics_row(
    name: str,
    actual,
    predictions,
    race_ids,
    qatar_setting: str,
) -> dict:
    actual = pd.to_numeric(pd.Series(actual), errors="coerce").to_numpy(dtype=float)
    predictions = pd.to_numeric(pd.Series(predictions), errors="coerce").to_numpy(dtype=float)
    low, high = race_bootstrap_ci(
        actual,
        predictions,
        np.asarray(race_ids, dtype=str),
        n=1000,
        seed=0,
    )
    return {
        "baseline": name,
        "qatar_setting": qatar_setting,
        "n": int(actual.size),
        "mae": mae(actual, predictions),
        "mae_ci_low": low,
        "mae_ci_high": high,
        "rmse": rmse(actual, predictions),
        "median_ae": median_ae(actual, predictions),
        "within_0.25s": within(actual, predictions, 0.25),
        "within_0.5s": within(actual, predictions, 0.5),
        "within_1.0s": within(actual, predictions, 1.0),
    }


def setup_a(exclude_mandated: bool) -> tuple[pd.DataFrame, str]:
    data = _frame("2023", exclude_mandated)
    folds = get_split("cv_2023_by_race")["folds"]
    predictions = {name: np.empty(len(data), dtype=float) for name in BASELINES}
    covered = np.zeros(len(data), dtype=bool)
    actual = data["target_pace_delta"].to_numpy(dtype=float)
    race_ids = data["race_id"].astype(str).to_numpy()
    predictions.pop("B3_circuit_prior")

    for fold in folds:
        train_races = fold["train"]["2023"]
        evaluate_races = fold["evaluate"]["2023"]
        train = _filter_races(data, "2023", train_races)
        evaluate = _filter_races(data, "2023", evaluate_races)
        evaluate_ids = evaluate["event_id"].astype(str).tolist()
        positions = {
            str(event_id): index
            for index, event_id in enumerate(data["event_id"].astype(str).tolist())
        }
        for name in predictions:
            values = BASELINES[name](train, evaluate).to_numpy(dtype=float)
            for event_id, value in zip(evaluate_ids, values):
                index = positions[event_id]
                predictions[name][index] = value
                covered[index] = True

    if not covered.all():
        raise RuntimeError("Setup A did not produce predictions for every common 2023 event")

    qatar_setting = "exclude_mandated=True" if exclude_mandated else "exclude_mandated=False"
    rows = []
    for name in ("B0_zero", "B1_median", "B2_transition", "B4_race_context"):
        rows.append(_metrics_row(name, actual, predictions[name], race_ids, qatar_setting))
    return pd.DataFrame(rows), "B3_circuit_prior skipped in 2023 because its circuit priors are unavailable"


def setup_b(exclude_mandated: bool) -> tuple[pd.DataFrame, pd.DataFrame]:
    split = get_split("exp1_dev")
    train = _frame("2023", exclude_mandated)
    evaluate = _frame("2024", exclude_mandated)
    train = _filter_races(train, "2023", split["train"]["2023"])
    evaluate = _filter_races(evaluate, "2024", split["evaluate"]["2024"])

    actual = evaluate["target_pace_delta"].to_numpy(dtype=float)
    race_ids = evaluate["race_id"].astype(str).to_numpy()
    qatar_setting = "exclude_mandated=True" if exclude_mandated else "exclude_mandated=False"
    rows = []
    prediction_frame = pd.DataFrame({
        "event_id": evaluate["event_id"].astype(str),
        "race_id": evaluate["race_id"].astype(str),
        "target_pace_delta": actual,
    })

    for name, function in BASELINES.items():
        values = function(train, evaluate).to_numpy(dtype=float)
        rows.append(_metrics_row(name, actual, values, race_ids, qatar_setting))
        prediction_frame[name] = values

    return pd.DataFrame(rows), prediction_frame


def _table(frame: pd.DataFrame) -> str:
    lines = [
        "| Baseline | n | MAE | MAE 95% CI | RMSE | Median AE | Within 0.25 s | Within 0.5 s | Within 1.0 s |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in frame.to_dict(orient="records"):
        lines.append(
            f"| {row['baseline']} | {row['n']} | {row['mae']:.4f} s | "
            f"[{row['mae_ci_low']:.4f}, {row['mae_ci_high']:.4f}] s | "
            f"{row['rmse']:.4f} s | {row['median_ae']:.4f} s | "
            f"{row['within_0.25s']:.4f} | {row['within_0.5s']:.4f} | "
            f"{row['within_1.0s']:.4f} |"
        )
    return "\n".join(lines)


def main() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)

    setup_a_rows = []
    setup_a_notes = []
    setup_b_rows = []
    prediction_frames = []
    for exclude_mandated in (False, True):
        rows_a, note = setup_a(exclude_mandated)
        setup_a_rows.append(rows_a)
        setup_a_notes.append(note)
        rows_b, predictions = setup_b(exclude_mandated)
        setup_b_rows.append(rows_b)
        if not exclude_mandated:
            prediction_frames.append(predictions)

    setup_a_table = pd.concat(setup_a_rows, ignore_index=True)
    setup_b_table = pd.concat(setup_b_rows, ignore_index=True)
    setup_a_table.to_csv(RESULTS / "phase09_setupA.csv", index=False)
    setup_b_table.to_csv(RESULTS / "phase09_setupB.csv", index=False)
    prediction_frames[0].to_csv(
        RESULTS / "phase09_predictions_setupB.csv",
        index=False,
    )

    lines = [
        "# Phase 09: Baseline Results",
        "",
        "## Setup A: leave-one-race-out 2023",
        "",
        "B3 circuit prior is skipped because its prior fields are unavailable in 2023.",
        "",
    ]
    for qatar_setting, frame in zip(
        ("exclude_mandated=False", "exclude_mandated=True"),
        setup_a_rows,
    ):
        lines.extend([f"### {qatar_setting}", "", _table(frame), ""])

    lines.extend(["## Setup B: 2023 train -> 2024 evaluate", ""])
    for qatar_setting, frame in zip(
        ("exclude_mandated=False", "exclude_mandated=True"),
        setup_b_rows,
    ):
        lines.extend([f"### {qatar_setting}", "", _table(frame), ""])

    best_full = setup_b_rows[0].sort_values("mae").iloc[0]
    best_no_qatar = setup_b_rows[1].sort_values("mae").iloc[0]
    ranking_full = setup_b_rows[0].sort_values("mae")["baseline"].tolist()
    ranking_no_qatar = setup_b_rows[1].sort_values("mae")["baseline"].tolist()
    overlap = (
        best_full["mae_ci_low"] <= best_no_qatar["mae_ci_high"]
        and best_no_qatar["mae_ci_low"] <= best_full["mae_ci_high"]
    )

    lines.extend([
        "## Plain reading",
        "",
        f"Best in the full Setup B is **{best_full['baseline']}** at "
        f"{best_full['mae']:.4f} s MAE "
        f"[{best_full['mae_ci_low']:.4f}, {best_full['mae_ci_high']:.4f}] s.",
        f"The no-Qatar setup ranks **{ranking_no_qatar[0]}** first at "
        f"{best_no_qatar['mae']:.4f} s MAE "
        f"[{best_no_qatar['mae_ci_low']:.4f}, {best_no_qatar['mae_ci_high']:.4f}] s.",
        f"The Setup B CI overlap check is {'yes' if overlap else 'no'}.",
        f"The full-setup ranking is {', '.join(ranking_full)}; "
        f"the no-Qatar ranking is {', '.join(ranking_no_qatar)}.",
        "",
        "## Phase 10 bar",
        "",
        f"Every later model must beat {best_full['baseline']} on Setup B: "
        f"{best_full['mae']:.4f} s MAE "
        f"[{best_full['mae_ci_low']:.4f}, {best_full['mae_ci_high']:.4f}] s.",
        "",
    ])
    REPORT.write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
