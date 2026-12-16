"""Build the small, checked data bundle used by the replay app."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
APP_DATA = Path(__file__).resolve().parent / "data"

EXPECTED_HASHES = {
    # The 2024 prediction file has no checksum sidecar, so its committed bytes are pinned here.
    "2024": "923c69d13aaf8eaa346cdaf29ff6915a9c97b1423b65f345da0a2ceb8876d02d",
    "2025": "71de340225c886d1d44181d9f7045b348bea9218379e0dd9edd011f19780eb7d",
    "2026": "08ed84d24e4fa813e53295fc2930e77eb5b59ef19a22c3bf8c25eb6b931d3a7d",
}
EXPECTED_ROWS = {"2024": 441, "2025": 375, "2026": 254}
SEASON_LABELS = {
    "2024": "Validation",
    "2025": "First test",
    "2026": "Final test",
}

MODELS = (
    ("huber_ridge", "Huber ridge", "huber_ridge"),
    ("b1", "B1", "B1_median"),
    ("mlp", "MLP", "mlp"),
    ("e1_event_ridge", "E1 event ridge", "event_sequence_ridge"),
    ("e2_event_lstm", "E2 event LSTM", "event_sequence_lstm"),
    ("rnn_v4", "RNN V4 rollout", "rnn_variant"),
    ("lstm_v4", "LSTM V4 rollout", "lstm_v4"),
    ("bl_e2", "BL-E2", "BL-E2"),
    ("bl_rnn", "BL-RNN", "BL-RNN"),
)


def verify_sha256(path: Path, expected: str) -> str:
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}"
        )
    return actual


def _prediction_path(root: Path, season: str) -> Path:
    files = {
        "2024": "phase13_predictions_setupB.csv",
        "2025": "phase16_predictions_2025.csv",
        "2026": "phase18_predictions_2026.csv",
    }
    return root / "results" / files[season]


def _verify_prediction_source(root: Path, season: str) -> Path:
    path = _prediction_path(root, season)
    if season in {"2025", "2026"}:
        sidecar = path.with_suffix(".sha256")
        sidecar_text = sidecar.read_text(encoding="utf-8").strip()
        declared = sidecar_text.split()[0].lower()
        if declared != EXPECTED_HASHES[season]:
            raise ValueError(
                f"Unexpected SHA-256 recorded in {sidecar}: {declared}"
            )
    verify_sha256(path, EXPECTED_HASHES[season])
    return path


def read_verified_predictions(root: Path, season: str) -> pd.DataFrame:
    path = _verify_prediction_source(root, season)
    frame = pd.read_csv(path, dtype={"event_id": "string", "race_id": "string"})
    frame["event_id"] = frame["event_id"].astype(str)
    frame["race_id"] = frame["race_id"].astype(str)
    if len(frame) != EXPECTED_ROWS[season]:
        raise ValueError(
            f"{season} predictions have {len(frame)} rows; "
            f"expected {EXPECTED_ROWS[season]}"
        )
    if frame["event_id"].duplicated().any():
        raise ValueError(f"{season} predictions contain duplicate event_id values")
    return frame


def derive_2024_blends(
    root: Path,
    predictions: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    blend_specs = {
        "BL-E2": ("event_sequence_lstm", "BLE2"),
        "BL-RNN": ("rnn_variant", "BLRNN"),
    }
    phase14 = pd.read_csv(root / "results" / "phase14_blends.csv")
    derived_metadata: dict[str, dict[str, Any]] = {}
    result = predictions.copy()
    for display_name, (component_column, model_directory) in blend_specs.items():
        config_path = root / "models" / "setupB" / model_directory / "config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        weight = float(config["hyperparameters"]["selected_sequence_weight"])
        if weight != 0.5:
            raise ValueError(f"{display_name} no longer uses the frozen 50/50 blend")
        if component_column not in result.columns or "huber_ridge" not in result.columns:
            raise ValueError(f"2024 source predictions are missing {display_name} components")
        result[display_name] = (
            0.5 * pd.to_numeric(result["huber_ridge"], errors="raise")
            + 0.5 * pd.to_numeric(result[component_column], errors="raise")
        )
        selected = phase14.loc[
            phase14["blend"].eq(display_name)
            & phase14["sequence_weight"].eq(0.5)
            & phase14["chosen_weight"].astype(str).str.lower().eq("true")
        ]
        if len(selected) != 1:
            raise ValueError(f"Expected one selected Phase 14 result row for {display_name}")
        report_mae = float(selected.iloc[0]["mae_2024"])
        derived_mae = float(
            np.mean(
                np.abs(
                    result[display_name].to_numpy(dtype=float)
                    - result["target_pace_delta"].to_numpy(dtype=float)
                )
            )
        )
        if f"{derived_mae:.6f}" != f"{report_mae:.6f}":
            raise ValueError(
                f"Derived 2024 {display_name} MAE {derived_mae:.9f} does not match "
                f"phase14_blends.csv {report_mae:.9f} to six decimals"
            )
        expected_maes = {"BL-E2": 0.552401, "BL-RNN": 0.563005}
        if f"{derived_mae:.6f}" != f"{expected_maes[display_name]:.6f}":
            raise ValueError(
                f"Derived 2024 {display_name} MAE {derived_mae:.6f} does not match "
                f"the registered check {expected_maes[display_name]:.6f}"
            )
        derived_metadata[display_name] = {
            "formula": f"0.5 * huber_ridge + 0.5 * {component_column}",
            "source": "results/phase13_predictions_setupB.csv",
            "source_sha256": EXPECTED_HASHES["2024"],
            "validation": "results/phase14_blends.csv",
            "validated_mae_s_per_lap": round(derived_mae, 6),
        }
    return result, derived_metadata


def _source_prediction_column(season: str, column: str) -> str:
    if season == "2026":
        return f"v2_{column}"
    return column


def _model_input_columns(root: Path) -> list[str]:
    config_path = root / "models" / "final" / "HuberRidge" / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return list(
        config["_persistence"]["preprocessor"]["input_features"]
    )


def _read_matching_features(
    root: Path,
    season: str,
    event_ids: set[str],
    input_columns: list[str],
) -> pd.DataFrame:
    path = root / "data" / "processed" / f"rebound_features_{season}.csv"
    required = list(
        dict.fromkeys(
            [
                "event_id",
                "season",
                "race_id",
                "driver_id",
                "team",
                "transition",
                "pit_in_lap",
                "old_tyre_age",
                "target_pace_delta",
                "target_evaluable",
                *input_columns,
            ]
        )
    )
    matches: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        usecols=required,
        dtype={"event_id": "string", "race_id": "string", "driver_id": "string"},
        chunksize=50_000,
    ):
        selected = chunk.loc[chunk["event_id"].astype(str).isin(event_ids)]
        if not selected.empty:
            matches.append(selected)
    if not matches:
        raise ValueError(f"No evaluated stops matched in {path}")
    result = pd.concat(matches, ignore_index=True)
    result["event_id"] = result["event_id"].astype(str)
    result["race_id"] = result["race_id"].astype(str)
    result["driver_id"] = result["driver_id"].astype(str)
    if result["event_id"].duplicated().any():
        raise ValueError(f"Duplicate evaluated event_id values in {path}")
    if set(result["event_id"]) != event_ids:
        missing = sorted(event_ids - set(result["event_id"]))
        raise ValueError(f"Features missing evaluated event IDs in {path}: {missing[:5]}")
    if not result["target_evaluable"].map(_as_bool).all():
        raise ValueError(f"Prediction file includes a non-evaluable event in {path}")
    return result


def _as_bool(value: Any) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    return str(value).strip().lower() in {"true", "1"}


def _read_event_laps(features: pd.DataFrame, path: Path) -> pd.DataFrame:
    event_windows: dict[tuple[str, str], list[tuple[str, int, int]]] = {}
    for row in features[["event_id", "race_id", "driver_id", "pit_in_lap"]].to_dict(
        orient="records"
    ):
        pin_value = pd.to_numeric(pd.Series([row["pit_in_lap"]]), errors="coerce").iloc[0]
        if pd.isna(pin_value):
            raise ValueError(f"Missing pit-in lap for evaluated event {row['event_id']}")
        pin = int(pin_value)
        key = (str(row["race_id"]), str(row["driver_id"]))
        event_windows.setdefault(key, []).append(
            (str(row["event_id"]), max(1, pin - 8), pin + 3)
        )

    required = [
        "race_id",
        "race_name",
        "driver_id",
        "driver_code",
        "team",
        "lap_number",
        "lap_time_seconds",
        "tyre_compound",
    ]
    race_ids = {key[0] for key in event_windows}
    driver_ids = {key[1] for key in event_windows}
    selected_chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        path,
        usecols=required,
        dtype={"race_id": "string", "driver_id": "string"},
        chunksize=50_000,
    ):
        chunk = chunk.loc[
            chunk["race_id"].astype(str).isin(race_ids)
            & chunk["driver_id"].astype(str).isin(driver_ids)
        ]
        if chunk.empty:
            continue
        chunk["lap_number"] = pd.to_numeric(chunk["lap_number"], errors="coerce")
        for key, group in chunk.groupby(["race_id", "driver_id"], sort=False):
            windows = event_windows.get((str(key[0]), str(key[1])), [])
            if not windows:
                continue
            for event_id, lower, upper in windows:
                rows = group.loc[
                    chunk.loc[group.index, "lap_number"].between(lower, upper)
                ].copy()
                if rows.empty:
                    continue
                rows["event_id"] = event_id
                rows["lap_number"] = rows["lap_number"].astype(int)
                selected_chunks.append(rows)
    if not selected_chunks:
        raise ValueError(f"No laps matched evaluated stops in {path}")
    result = pd.concat(selected_chunks, ignore_index=True)
    if result.duplicated(["event_id", "lap_number"]).any():
        raise ValueError(f"Duplicate event lap rows found in {path}")
    return result


def _compound_transition(value: Any) -> tuple[str, str]:
    parts = str(value).strip().upper().split(">")
    if len(parts) != 2 or any(part not in {"SOFT", "MEDIUM", "HARD"} for part in parts):
        raise ValueError(f"Unsupported compound transition: {value!r}")
    return parts[0], parts[1]


def _lap_role(lap_number: int, pit_in_lap: int) -> str:
    offset = lap_number - pit_in_lap
    if -8 <= offset <= -4:
        return "history"
    if -3 <= offset <= -1:
        return "pre_window"
    if offset == 0:
        return "in_lap"
    if offset == 1:
        return "out_lap"
    if offset in {2, 3}:
        return "target"
    raise ValueError(f"Lap {lap_number} falls outside its stop window")


def _report_table(text: str, heading: str) -> list[list[str]]:
    try:
        section = text.split(heading, 1)[1]
    except IndexError as exc:
        raise ValueError(f"Report table heading not found: {heading}") from exc
    table_lines: list[str] = []
    in_table = False
    for line in section.splitlines():
        if line.strip().startswith("|"):
            in_table = True
            table_lines.append(line)
        elif in_table:
            break
    if len(table_lines) < 3:
        raise ValueError(f"No Markdown table found after {heading}")
    rows = []
    for line in table_lines:
        cells = [cell.strip().strip("`") for cell in line.strip().strip("|").split("|")]
        if all(set(cell) <= {"-", ":", " "} for cell in cells):
            continue
        rows.append(cells)
    return rows


def _reported_maes(text: str, season: str) -> dict[str, float]:
    table_specs = {
        "2024": ("### 2024 Setup B versus 2025 exp2", 1),
        "2025": ("### 2025", 2),
        "2026": ("### All nine model-v2 models", 2),
    }
    heading, mae_index = table_specs[season]
    rows = _report_table(text, heading)
    return {row[0]: float(row[mae_index]) for row in rows[1:]}


def _reported_2025_xray(text: str) -> dict[str, dict[str, float]]:
    rows = _report_table(text, "## 5. Model X-Ray (2025 backtest)")
    header = rows[0]
    indices = {
        "prediction_sd_s_per_lap": header.index("Prediction SD (s/lap)"),
        "actual_sd_s_per_lap": header.index("Actual SD (s/lap)"),
        "pearson_r": header.index("Pearson r"),
    }
    return {
        row[0]: {name: float(row[index]) for name, index in indices.items()}
        for row in rows[1:]
        if row[0]
        in {"Huber ridge", "E2 event LSTM", "RNN V4 rollout", "LSTM V4 rollout"}
    }


def _reported_learning_curve(text: str) -> dict[str, Any]:
    rows = _report_table(
        text,
        "### Development learning curve: 2023 races to 2024",
    )
    header = rows[0]
    fraction_index = header.index("2023 race fraction")
    model_index = header.index("model")
    mae_index = header.index("MAE (s/lap)")
    values = {
        (row[model_index], float(row[fraction_index])): float(row[mae_index])
        for row in rows[1:]
    }
    return {
        "huber_ridge_mae_75_to_100_s_per_lap": [
            values[("Huber ridge", 0.75)],
            values[("Huber ridge", 1.0)],
        ],
        "mlp_mae_75_to_100_s_per_lap": [
            values[("MLP", 0.75)],
            values[("MLP", 1.0)],
        ],
        "e2_mae_75_to_100_s_per_lap": [
            values[("E2 event LSTM", 0.75)],
            values[("E2 event LSTM", 1.0)],
        ],
        "rnn_v4_mae_75_to_100_s_per_lap": [
            values[("RNN V4 rollout", 0.75)],
            values[("RNN V4 rollout", 1.0)],
        ],
        "rnn_v4_mae_25_percent_s_per_lap": values[("RNN V4 rollout", 0.25)],
    }


def _official_result(text: str, season: str) -> dict[str, float]:
    heading = "## 2. The answer" if season == "2025" else "## 4. 2026 final test"
    try:
        section = text.split(heading, 1)[1].split("\n## ", 1)[0]
    except IndexError as exc:
        raise ValueError(f"Official result section not found for {season}") from exc
    section = section.replace("−", "-")
    match = re.search(
        r"Huber ridge MAE was (-?[0-9.]+) s/lap and B1 MAE was "
        r"(-?[0-9.]+) s/lap, a difference of (-?[0-9.]+) s/lap\."
        r".*?95% CI.*?(-?[0-9.]+) to (-?[0-9.]+) s/lap",
        section,
        flags=re.DOTALL,
    )
    if match is None:
        raise ValueError(f"Could not read the reported official result for {season}")
    huber, b1, difference, low, high = map(float, match.groups())
    return {
        "huber_mae_s_per_lap": huber,
        "b1_mae_s_per_lap": b1,
        "difference_s_per_lap": difference,
        "ci_low_s_per_lap": low,
        "ci_high_s_per_lap": high,
    }


def _feature_summary(stops: pd.DataFrame, model_slug: str) -> dict[str, float]:
    errors = stops[f"abs_error_{model_slug}_s_per_lap"].to_numpy(dtype=float)
    return {
        "mae_s_per_lap": float(np.mean(errors)),
        "within_0_25_share": float(np.mean(errors <= 0.25)),
        "within_0_5_share": float(np.mean(errors <= 0.5)),
        "within_1_0_share": float(np.mean(errors <= 1.0)),
    }


def choose_featured_stops(stops: pd.DataFrame, season: str) -> list[dict[str, str]]:
    frame = stops.loc[stops["season"].astype(str).eq(season)].copy()
    if frame.empty:
        raise ValueError(f"No stops available for featured season {season}")
    frame = frame.sort_values("event_id", kind="mergesort").reset_index(drop=True)
    huber_error = frame["abs_error_huber_ridge_s_per_lap"]
    selections = (
        (
            "spot_on",
            "Spot on",
            frame.loc[frame["actual_s_per_lap"].abs().ge(2.0)]
            .sort_values(
                ["abs_error_huber_ridge_s_per_lap", "event_id"],
                kind="mergesort",
            )
            .head(1),
        ),
        (
            "big_miss",
            "Big miss",
            frame.sort_values(
                ["abs_error_huber_ridge_s_per_lap", "event_id"],
                ascending=[False, True],
                kind="mergesort",
            ).head(1),
        ),
        (
            "lstm_disagreement",
            "Where the LSTM fails",
            frame.assign(
                _difference=(
                    frame["pred_huber_ridge_s_per_lap"]
                    - frame["pred_lstm_v4_s_per_lap"]
                ).abs()
            )
            .sort_values(
                ["_difference", "event_id"],
                ascending=[False, True],
                kind="mergesort",
            )
            .head(1),
        ),
        (
            "typical",
            "A typical stop",
            frame.assign(_median_distance=(huber_error - huber_error.median()).abs())
            .sort_values(
                ["_median_distance", "event_id"],
                kind="mergesort",
            )
            .head(1),
        ),
    )
    result = []
    for key, label, chosen in selections:
        if chosen.empty:
            raise ValueError(f"No candidate for featured stop {key} in {season}")
        result.append(
            {"key": key, "label": label, "season": season, "event_id": str(chosen.iloc[0]["event_id"])}
        )
    return result


def build_bundle(root: Path = ROOT, output_dir: Path = APP_DATA) -> int:
    input_columns = _model_input_columns(root)
    report_text = (root / "reports" / "final_results.md").read_text(encoding="utf-8")
    all_stops: list[pd.DataFrame] = []
    all_laps: list[pd.DataFrame] = []
    what_if_features: pd.DataFrame | None = None
    derived_2024_metadata: dict[str, dict[str, Any]] = {}

    for season in ("2024", "2025", "2026"):
        predictions = read_verified_predictions(root, season)
        if season == "2024":
            predictions, derived_2024_metadata = derive_2024_blends(root, predictions)
        event_ids = set(predictions["event_id"])
        features = _read_matching_features(root, season, event_ids, input_columns)
        feature_targets = pd.to_numeric(features["target_pace_delta"], errors="coerce")
        prediction_targets = predictions.set_index("event_id").loc[
            features["event_id"], "target_pace_delta"
        ].to_numpy(dtype=float)
        target_diff = np.abs(feature_targets.to_numpy(dtype=float) - prediction_targets)
        if target_diff.size and float(np.max(target_diff)) >= 1e-12:
            raise ValueError(
                f"{season} feature targets differ from committed predictions by "
                f"{float(np.max(target_diff)):.17g}"
            )

        source_columns = {
            slug: _source_prediction_column(season, column)
            for slug, _, column in MODELS
        }
        missing = sorted(
            {column for column in source_columns.values() if column not in predictions.columns}
        )
        if missing:
            raise ValueError(f"{season} predictions are missing model columns: {missing}")

        rows = features[["event_id", "race_id", "driver_id", "season"]].copy()
        rows["season"] = season
        rows = rows.merge(
            predictions[["event_id", "target_pace_delta", *source_columns.values()]],
            on="event_id",
            how="inner",
            validate="one_to_one",
        )
        if len(rows) != EXPECTED_ROWS[season]:
            raise ValueError(
                f"{season} evaluated feature join has {len(rows)} rows; "
                f"expected {EXPECTED_ROWS[season]}"
            )
        for slug, _, _ in MODELS:
            source_column = source_columns[slug]
            prediction_values = pd.to_numeric(rows[source_column], errors="coerce")
            if not np.isfinite(prediction_values.to_numpy(dtype=float)).all():
                raise ValueError(f"{season} has non-finite predictions in {source_column}")
            rows[f"pred_{slug}_s_per_lap"] = prediction_values.to_numpy(dtype=float)
            rows[f"abs_error_{slug}_s_per_lap"] = np.abs(
                prediction_values.to_numpy(dtype=float)
                - rows["target_pace_delta"].to_numpy(dtype=float)
            )
        rows = rows.rename(columns={"target_pace_delta": "actual_s_per_lap"})
        all_stops.append(rows)

        laps_path = root / "data" / "processed" / f"canonical_laps_{season}.csv"
        selected_laps = _read_event_laps(features, laps_path)
        feature_meta = features.set_index("event_id")
        prediction_lookup = predictions.set_index("event_id")
        stop_records = []
        lap_records = []
        for event_id, event_laps in selected_laps.groupby("event_id", sort=False):
            feature = feature_meta.loc[event_id]
            prediction = prediction_lookup.loc[event_id]
            pin = int(pd.to_numeric(pd.Series([feature["pit_in_lap"]]), errors="raise").iloc[0])
            event_laps = event_laps.sort_values("lap_number", kind="mergesort").copy()
            event_laps["role"] = event_laps["lap_number"].map(
                lambda lap: _lap_role(int(lap), pin)
            )
            pit_row = event_laps.loc[event_laps["lap_number"].eq(pin)]
            if pit_row.empty:
                raise ValueError(f"Evaluated event {event_id} has no pit-in lap")
            pit_row = pit_row.iloc[0]
            pre = event_laps.loc[event_laps["role"].eq("pre_window")]
            target = event_laps.loc[event_laps["role"].eq("target")]
            if len(pre) != 3 or len(target) != 2:
                raise ValueError(
                    f"Event {event_id} requires 3 reference and 2 target laps; "
                    f"found {len(pre)} and {len(target)}"
                )
            if pre["lap_time_seconds"].isna().any() or target["lap_time_seconds"].isna().any():
                raise ValueError(f"Event {event_id} has a missing reference or target lap time")
            old_compound, new_compound = _compound_transition(feature["transition"])
            race_name = str(pit_row["race_name"]).strip()
            driver_code = str(pit_row["driver_code"]).strip().upper()
            if not race_name or not driver_code or driver_code.lower() == "nan":
                raise ValueError(f"Event {event_id} is missing readable race or driver metadata")
            stop_records.append(
                {
                    "event_id": event_id,
                    "season": str(season),
                    "race_id": str(feature["race_id"]),
                    "race_name": race_name,
                    "driver_id": str(feature["driver_id"]),
                    "driver_code": driver_code,
                    "team": str(feature["team"]),
                    "pit_in_lap": pin,
                    "old_compound": old_compound,
                    "new_compound": new_compound,
                    "old_tyre_age_laps": float(feature["old_tyre_age"]),
                    "actual_s_per_lap": float(prediction["target_pace_delta"]),
                    **{
                        f"pred_{slug}_s_per_lap": float(prediction[source_columns[slug]])
                        for slug, _, _ in MODELS
                    },
                    **{
                        f"abs_error_{slug}_s_per_lap": float(
                            abs(
                                float(prediction[source_columns[slug]])
                                - float(prediction["target_pace_delta"])
                            )
                        )
                        for slug, _, _ in MODELS
                    },
                }
            )
            for lap in event_laps.to_dict(orient="records"):
                lap_records.append(
                    {
                        "event_id": event_id,
                        "season": str(season),
                        "lap_number": int(lap["lap_number"]),
                        "lap_offset_from_pit": int(lap["lap_number"]) - pin,
                        "lap_time_s": (
                            float(lap["lap_time_seconds"])
                            if pd.notna(lap["lap_time_seconds"])
                            else None
                        ),
                        "compound": (
                            str(lap["tyre_compound"]).upper()
                            if pd.notna(lap["tyre_compound"])
                            else ""
                        ),
                        "role": str(lap["role"]),
                    }
                )
        detailed_stops = pd.DataFrame(stop_records)
        prediction_stops = rows.set_index("event_id")
        detailed_stops = detailed_stops.merge(
            prediction_stops[
                [
                    "actual_s_per_lap",
                    *[
                        f"pred_{slug}_s_per_lap"
                        for slug, _, _ in MODELS
                    ],
                    *[
                        f"abs_error_{slug}_s_per_lap"
                        for slug, _, _ in MODELS
                    ],
                ]
            ],
            left_on="event_id",
            right_index=True,
            how="left",
            suffixes=("", "_checked"),
            validate="one_to_one",
        )
        for column in (
            "actual_s_per_lap",
            *[f"pred_{slug}_s_per_lap" for slug, _, _ in MODELS],
            *[f"abs_error_{slug}_s_per_lap" for slug, _, _ in MODELS],
        ):
            checked = detailed_stops.pop(f"{column}_checked")
            if not np.all(
                np.abs(detailed_stops[column].to_numpy(dtype=float) - checked.to_numpy(dtype=float))
                < 1e-12
            ):
                raise ValueError(f"Lap metadata and predictions disagree for {season} {column}")
        all_stops[-1] = detailed_stops
        all_laps.append(pd.DataFrame(lap_records))

        if season == "2026":
            what_if_features = features.set_index("event_id").loc[
                predictions["event_id"], input_columns
            ].reset_index()
            what_if_features["event_id"] = predictions["event_id"].to_numpy()

    stops = pd.concat(all_stops, ignore_index=True)
    stops = stops.sort_values(["season", "event_id"], kind="mergesort").reset_index(drop=True)
    laps = pd.concat(all_laps, ignore_index=True)
    laps = laps.sort_values(
        ["season", "event_id", "lap_number"], kind="mergesort"
    ).reset_index(drop=True)
    if len(stops) != sum(EXPECTED_ROWS.values()):
        raise ValueError(f"Bundle has {len(stops)} stops; expected 1070")
    if what_if_features is None or len(what_if_features) != EXPECTED_ROWS["2026"]:
        raise ValueError("The 2026 what-if feature bundle is incomplete")

    summary: dict[str, Any] = {
        "seasons": {},
        "official_test_results": {},
        "derived_prediction_columns": {"2024": derived_2024_metadata},
    }
    reported_xray = _reported_2025_xray(report_text)
    for season in ("2024", "2025", "2026"):
        season_stops = stops.loc[stops["season"].eq(season)].copy()
        reported_maes = _reported_maes(report_text, season)
        model_summaries: dict[str, Any] = {}
        for slug, model_name, _ in MODELS:
            stats = _feature_summary(season_stops, slug)
            if model_name not in reported_maes:
                raise ValueError(f"{model_name} MAE is missing from the {season} report table")
            if f"{stats['mae_s_per_lap']:.3f}" != f"{reported_maes[model_name]:.3f}":
                raise ValueError(
                    f"{season} {model_name} MAE is {stats['mae_s_per_lap']:.6f}; "
                    f"report says {reported_maes[model_name]:.3f}"
                )
            stats["reported_mae_s_per_lap"] = reported_maes[model_name]
            model_summaries[slug] = stats

        distributions: dict[str, Any] = {}
        for slug in ("huber_ridge", "lstm_v4"):
            values = season_stops[f"pred_{slug}_s_per_lap"].to_numpy(dtype=float)
            distributions[slug] = {
                "mean_s_per_lap": float(np.mean(values)),
                "sd_s_per_lap": float(np.std(values, ddof=0)),
                "correlation_with_actual": float(
                    np.corrcoef(values, season_stops["actual_s_per_lap"].to_numpy(dtype=float))[0, 1]
                ),
            }
        actual = season_stops["actual_s_per_lap"].to_numpy(dtype=float)
        distributions["actual"] = {
            "mean_s_per_lap": float(np.mean(actual)),
            "sd_s_per_lap": float(np.std(actual, ddof=0)),
        }
        summary["seasons"][season] = {
            "label": SEASON_LABELS[season],
            "n_stops": int(len(season_stops)),
            "n_races_with_evaluated_stops": int(season_stops["race_id"].nunique()),
            "models": model_summaries,
            "prediction_distributions": distributions,
        }
        summary["seasons"][season]["n_races"] = int(
            season_stops["race_id"].nunique()
        )
        if season in {"2025", "2026"}:
            summary["official_test_results"][season] = _official_result(report_text, season)

    for model_key, report_name in (
        ("huber_ridge", "Huber ridge"),
        ("lstm_v4", "LSTM V4 rollout"),
    ):
        for field in ("prediction_sd_s_per_lap", "actual_sd_s_per_lap"):
            observed = (
                summary["seasons"]["2025"]["prediction_distributions"][model_key][
                    "sd_s_per_lap"
                ]
                if field == "prediction_sd_s_per_lap"
                else summary["seasons"]["2025"]["prediction_distributions"]["actual"][
                    "sd_s_per_lap"
                ]
            )
            if f"{observed:.3f}" != f"{reported_xray[report_name][field]:.3f}":
                raise ValueError(f"2025 {report_name} spread does not match final_results.md")
        observed_r = summary["seasons"]["2025"]["prediction_distributions"][model_key][
            "correlation_with_actual"
        ]
        if f"{observed_r:.3f}" != f"{reported_xray[report_name]['pearson_r']:.3f}":
            raise ValueError(f"2025 {report_name} correlation does not match final_results.md")

    manifest_path = root / "configs" / "split_manifest.json"
    split_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    race_ids_2026 = split_manifest["experiments"]["exp3_final"]["evaluate"]["2026"]["race_ids"]
    if len(race_ids_2026) != 23:
        raise ValueError(
            f"The committed final split lists {len(race_ids_2026)} 2026 races, expected 23"
        )
    summary["seasons"]["2026"]["n_races"] = len(race_ids_2026)
    summary["seasons"]["2026"]["races_without_evaluated_stops"] = sorted(
        set(race_ids_2026) - set(stops.loc[stops["season"].eq("2026"), "race_id"])
    )
    if summary["seasons"]["2026"]["races_without_evaluated_stops"] != [
        "2026_las_vegas_grand_prix"
    ]:
        raise ValueError("The 2026 no-stop race list differs from the final test report")
    summary["sequence_model_evidence_2025"] = {
        "huber_ridge": reported_xray["Huber ridge"],
        "sequence_models_2025": {
            "E2 event LSTM": reported_xray["E2 event LSTM"],
            "RNN V4 rollout": reported_xray["RNN V4 rollout"],
            "LSTM V4 rollout": reported_xray["LSTM V4 rollout"],
        },
        "actual_sd_s_per_lap": reported_xray["Huber ridge"]["actual_sd_s_per_lap"],
        "learning_curve": _reported_learning_curve(report_text),
    }
    summary["seasons"]["2026"]["within_0_5_percent"] = int(
        round(100 * summary["seasons"]["2026"]["models"]["huber_ridge"]["within_0_5_share"])
    )
    summary["seasons"]["2026"]["mae_better_than_b1_s_per_lap"] = float(
        summary["seasons"]["2026"]["models"]["b1"]["mae_s_per_lap"]
        - summary["seasons"]["2026"]["models"]["huber_ridge"]["mae_s_per_lap"]
    )

    featured = {
        season: choose_featured_stops(stops, season)
        for season in ("2025", "2026")
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    stops.to_csv(output_dir / "stops.csv", index=False, float_format="%.17g")
    laps.to_csv(output_dir / "laps.csv", index=False, float_format="%.17g")
    what_if_features.to_csv(
        output_dir / "what_if_features.csv",
        index=False,
        float_format="%.17g",
    )
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    (output_dir / "featured.json").write_text(
        json.dumps(featured, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    written_stops = pd.read_csv(
        output_dir / "stops.csv",
        dtype={"event_id": "string", "season": "string"},
    )
    for season in ("2024", "2025", "2026"):
        verified_source = read_verified_predictions(root, season)
        if season == "2024":
            verified_source, _ = derive_2024_blends(root, verified_source)
        bundled = written_stops.loc[written_stops["season"].eq(season)].set_index("event_id")
        source = verified_source.set_index("event_id").loc[bundled.index]
        if len(bundled) != EXPECTED_ROWS[season]:
            raise ValueError(f"Written {season} bundle has an unexpected row count")
        for slug, _, column in MODELS:
            source_column = _source_prediction_column(season, column)
            difference = np.abs(
                bundled[f"pred_{slug}_s_per_lap"].to_numpy(dtype=float)
                - source[source_column].to_numpy(dtype=float)
            )
            if difference.size and float(np.max(difference)) >= 1e-12:
                raise ValueError(
                    f"Written {season} {slug} predictions differ from their checked "
                    f"source by {float(np.max(difference)):.17g}"
                )
        actual_difference = np.abs(
            bundled["actual_s_per_lap"].to_numpy(dtype=float)
            - source["target_pace_delta"].to_numpy(dtype=float)
        )
        if actual_difference.size and float(np.max(actual_difference)) >= 1e-12:
            raise ValueError(f"Written {season} targets differ from the checked source")
    size = sum(path.stat().st_size for path in output_dir.iterdir() if path.is_file())
    if size >= 5 * 1024 * 1024:
        raise ValueError(f"App data bundle is {size} bytes; it must stay under 5 MB")
    return size


if __name__ == "__main__":
    bundle_size = build_bundle()
    print(f"Built app/data bundle: {bundle_size:,} bytes")
