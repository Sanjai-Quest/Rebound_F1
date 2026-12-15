"""Leakage and data-integrity checks for the REBOUND datasets."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SEASONS = ("2023", "2024", "2025")
PROCESSED = ROOT / "data" / "processed"
MANIFESTS = ROOT / "data" / "manifests"
SCHEMA_PATH = ROOT / "configs" / "feature_schema.json"
SPLIT_PATH = ROOT / "configs" / "split_manifest.json"
AUDIT_REPORT = ROOT / "reports" / "leakage_audit.md"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _truth(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def check_split_manifest(manifest: dict) -> tuple[bool, str]:
    experiments = manifest.get("experiments", {})
    errors = []
    for name in ("exp1_dev", "exp2_backtest", "exp3_final"):
        split = experiments.get(name)
        if not split:
            errors.append(f"{name} missing")
            continue
        train_ids = {
            str(race)
            for race_ids in split.get("train", {}).values()
            for race in (race_ids if isinstance(race_ids, list) else race_ids.get("race_ids", []))
        }
        evaluate_ids = {
            str(race)
            for race_ids in split.get("evaluate", {}).values()
            if isinstance(race_ids, list)
            for race in race_ids
        }
        if train_ids & evaluate_ids:
            errors.append(f"{name} overlaps: {sorted(train_ids & evaluate_ids)}")
    folds = manifest.get("cv_2023_by_race", [])
    evaluated = []
    for fold in folds:
        train_ids = set(fold.get("train", {}).get("2023", []))
        evaluate_ids = set(fold.get("evaluate", {}).get("2023", []))
        if train_ids & evaluate_ids:
            errors.append(f"{fold.get('fold')} train/evaluate overlap")
        if len(evaluate_ids) != 1:
            errors.append(f"{fold.get('fold')} must evaluate exactly one race")
        evaluated.extend(evaluate_ids)
    if len(folds) != 22 or len(set(evaluated)) != 22:
        errors.append("CV must contain 22 unique leave-one-race-out folds")
    return not errors, "; ".join(errors) if errors else "All experiment and CV race sets are disjoint."


def _schema() -> dict:
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def _audit_target_features(schema: dict) -> tuple[bool, str]:
    target_names = {
        column["name"] for column in schema["columns"] if column["group"] == "target"
    }
    event_names = [
        column["name"]
        for column in schema["columns"]
        if column["dataset"] == "event" and column["group"] == "feature"
    ]
    seq_names = schema["sequence"]["step_features"] + schema["sequence"]["context_features"]
    rollout_inputs = list(schema["rollout"]["input_arrays"])
    offenders = target_names.intersection(event_names + seq_names + rollout_inputs)
    details = []
    if offenders:
        details.append(f"schema feature lists contain targets {sorted(offenders)}")
    from src.data.loaders import load_event_features
    from src.data.loaders import load_rollout, load_seq_windows

    for season in ("2023", "2024"):
        X, _, _ = load_event_features(season, common_only=False)
        leaked = target_names.intersection(X.columns)
        if leaked:
            details.append(f"{season} event loader returns {sorted(leaked)}")
        X_seq, X_ctx, _, _, _ = load_seq_windows(season)
        if X_seq.shape[2] != len(schema["sequence"]["step_features"]):
            details.append(f"{season} sequence loader feature width differs from schema")
        if X_ctx.shape[1] != len(schema["sequence"]["context_features"]):
            details.append(f"{season} sequence context width differs from schema")
        X_hist, X_ctx_1, X_ctx_2, _, _, _, _ = load_rollout(season, common_only=False)
        if X_hist.shape[2] != len(schema["sequence"]["step_features"]):
            details.append(f"{season} rollout history loader feature width differs from schema")
        if X_ctx_1.shape[1] != len(schema["sequence"]["context_features"]):
            details.append(f"{season} rollout step-1 context width differs from schema")
        if X_ctx_2.shape[1] != len(schema["sequence"]["context_features"]):
            details.append(f"{season} rollout step-2 context width differs from schema")
    for season in SEASONS:
        for filename in (f"seq_windows_{season}.npz", f"rebound_rollout_{season}.npz"):
            with np.load(PROCESSED / filename, allow_pickle=False) as data:
                names = []
                for key in ("step_feature_names", "ctx_feature_names"):
                    if key in data.files:
                        names.extend(data[key].astype(str).tolist())
                leaked = target_names.intersection(names)
                if leaked:
                    details.append(f"{filename} feature-name arrays contain {sorted(leaked)}")
    return not details, "; ".join(details) if details else "No target-block names appear in schema, loader X, or npz feature names."


def _audit_schema_order(schema: dict) -> tuple[bool, str]:
    errors = []
    expected_event = schema["event_columns"]
    for season in SEASONS:
        columns = pd.read_csv(PROCESSED / f"rebound_features_{season}.csv", nrows=0).columns.tolist()
        if columns != expected_event:
            errors.append(f"{season} event feature column order differs from schema")
        with np.load(PROCESSED / f"seq_windows_{season}.npz", allow_pickle=False) as data:
            if data["step_feature_names"].astype(str).tolist() != schema["sequence"]["step_features"]:
                errors.append(f"{season} sequence feature order differs from schema")
            if data["ctx_feature_names"].astype(str).tolist() != schema["sequence"]["context_features"]:
                errors.append(f"{season} sequence context order differs from schema")
        with np.load(PROCESSED / f"rebound_rollout_{season}.npz", allow_pickle=False) as data:
            if data["step_feature_names"].astype(str).tolist() != schema["sequence"]["step_features"]:
                errors.append(f"{season} rollout history feature order differs from schema")
            if data["ctx_feature_names"].astype(str).tolist() != schema["sequence"]["context_features"]:
                errors.append(f"{season} rollout context feature order differs from schema")
    return not errors, "; ".join(errors) if errors else "Event, sequence and rollout feature orders match the schema in all seasons."


def _audit_event_ids() -> tuple[bool, str]:
    errors = []
    for season in SEASONS:
        event_ids = set(
            pd.read_csv(
                PROCESSED / f"rebound_events_{season}.csv",
                usecols=["event_id"],
            )["event_id"].astype(str)
        )
        for path in (
            PROCESSED / f"rebound_features_{season}.csv",
            PROCESSED / f"rebound_rollout_index_{season}.csv",
            MANIFESTS / f"common_eval_events_{season}.csv",
            MANIFESTS / f"common_eval_events_{season}_no_qatar.csv",
        ):
            ids = set(pd.read_csv(path, usecols=["event_id"])["event_id"].astype(str))
            unknown = ids - event_ids
            if unknown:
                errors.append(f"{path.name} contains {len(unknown)} unknown event_ids")
    return not errors, "; ".join(errors) if errors else "All event, rollout and common-evaluation identifiers resolve within season."


def _audit_sequences() -> tuple[bool, str]:
    errors = []
    checked = 0
    for season in SEASONS:
        canonical = pd.read_csv(
            PROCESSED / f"canonical_laps_{season}.csv",
            usecols=[
                "race_id", "driver_id", "lap_number", "lap_start_time", "lap_end_time",
                "is_pit_in_lap", "is_pit_out_lap",
            ],
        )
        events = pd.read_csv(
            PROCESSED / f"rebound_events_{season}.csv",
            usecols=["race_id", "driver_id", "pit_in_lap", "pit_out_lap", "prediction_eligible"],
        )
        verified = set()
        for row in events.to_dict(orient="records"):
            pin = pd.to_numeric(row["pit_in_lap"], errors="coerce")
            pout = pd.to_numeric(row["pit_out_lap"], errors="coerce")
            if _truth(row["prediction_eligible"]) and pd.notna(pin) and pout == pin + 1:
                verified.add((str(row["race_id"]), str(row["driver_id"]), int(pin), int(pout)))
        lookup = {
            (str(row.race_id), str(row.driver_id), int(row.lap_number)): row
            for row in canonical.itertuples(index=False)
        }
        index = pd.read_csv(PROCESSED / f"seq_windows_index_{season}.csv")
        with np.load(PROCESSED / f"seq_windows_{season}.npz", allow_pickle=False) as arrays:
            names = arrays["step_feature_names"].astype(str).tolist()
            lap_idx = names.index("lap_number")
            history_numbers = arrays["X_seq"][:, :, lap_idx]
        for row_number, item in index.iterrows():
            race_id, driver_id = str(item["race_id"]), str(item["driver_id"])
            target_lap = int(item["target_lap_number"])
            target = lookup.get((race_id, driver_id, target_lap))
            if target is None or _truth(target.is_pit_in_lap) or _truth(target.is_pit_out_lap):
                errors.append(f"{season} sample {item['sample_id']} target is missing or a pit lap")
                continue
            hist = [int(round(value)) for value in history_numbers[row_number]]
            if any(lap >= target_lap for lap in hist):
                errors.append(f"{season} sample {item['sample_id']} history includes target/future lap")
                continue
            history_rows = [lookup.get((race_id, driver_id, lap)) for lap in hist]
            if any(row is None for row in history_rows):
                errors.append(f"{season} sample {item['sample_id']} history lap is absent")
                continue
            target_start = pd.to_numeric(target.lap_start_time, errors="coerce")
            history_ends = [pd.to_numeric(row.lap_end_time, errors="coerce") for row in history_rows]
            if pd.isna(target_start) or any(pd.isna(value) or value > target_start for value in history_ends):
                errors.append(f"{season} sample {item['sample_id']} history does not end before target start")
                continue
            all_laps = hist + [target_lap]
            jumps = []
            invalid_gap = False
            for i, (left, right) in enumerate(zip(all_laps, all_laps[1:])):
                gap = right - left
                if gap == 3 and (race_id, driver_id, left + 1, left + 2) in verified:
                    jumps.append(i + 1)
                elif gap != 1:
                    invalid_gap = True
                    break
            if invalid_gap or len(jumps) > 1:
                errors.append(f"{season} sample {item['sample_id']} has invalid/multiple pit jumps")
                continue
            declared = int(item["jump_position"])
            if declared != (jumps[0] if jumps else 0):
                errors.append(f"{season} sample {item['sample_id']} jump_position disagrees with source")
                continue
            if _truth(item["crosses_pit"]) != bool(jumps):
                errors.append(f"{season} sample {item['sample_id']} crosses_pit disagrees with source")
                continue
            checked += 1
    return not errors, "; ".join(errors[:8]) if errors else f"All {checked} sequence windows pass history timing, pit-jump and target-lap checks."


def _audit_rollouts(schema: dict) -> tuple[bool, str]:
    errors = []
    checked = 0
    context_names = schema["sequence"]["context_features"]
    if "lap_time_s" in context_names or any("future_lap" in name for name in context_names):
        errors.append("rollout context feature schema exposes a future lap-time field")
    for season in SEASONS:
        events = pd.read_csv(
            PROCESSED / f"rebound_events_{season}.csv",
            usecols=["event_id", "race_id", "driver_id", "pit_in_lap", "pit_out_lap"],
        ).set_index("event_id")
        laps = pd.read_csv(
            PROCESSED / f"canonical_laps_{season}.csv",
            usecols=[
                "race_id", "driver_id", "lap_number", "tyre_age_laps", "stint_lap_index",
                "tyre_compound", "fresh_tyre", "track_temp_asof",
            ],
        )
        out_lap_lookup = {
            (str(row.race_id), str(row.driver_id), int(row.lap_number)): row
            for row in laps.itertuples(index=False)
        }
        index = pd.read_csv(PROCESSED / f"rebound_rollout_index_{season}.csv")
        index = index.loc[index["included"].map(_truth)].copy()
        with np.load(PROCESSED / f"rebound_rollout_{season}.npz", allow_pickle=False) as arrays:
            history_names = arrays["step_feature_names"].astype(str).tolist()
            lap_idx = history_names.index("lap_number")
            history_laps = arrays["X_hist"][:, :, lap_idx]
            ctx_step2 = arrays["X_ctx_step2"]
            if len(index) != len(history_laps):
                errors.append(f"{season} rollout index/array row count differs")
                continue
            if any(arrays[name].shape[0] != len(history_laps) for name in ("X_ctx_step1", "X_ctx_step2")):
                errors.append(f"{season} rollout context arrays are misaligned")
                continue
            for item in index.itertuples(index=False):
                event = events.loc[item.event_id]
                pit_in = pd.to_numeric(event["pit_in_lap"], errors="coerce")
                pit_out = pd.to_numeric(event["pit_out_lap"], errors="coerce")
                if pd.isna(pit_in) or pd.isna(pit_out):
                    errors.append(f"{season} rollout {item.event_id} has no pit-in lap")
                    continue
                row = int(item.array_index)
                if np.any(history_laps[row] >= pit_in):
                    errors.append(f"{season} rollout {item.event_id} history reaches pit-in or later")
                    continue
                out_row = out_lap_lookup.get(
                    (str(event["race_id"]), str(event["driver_id"]), int(pit_out))
                )
                if out_row is None:
                    errors.append(f"{season} rollout {item.event_id} has no canonical out-lap")
                    continue
                compound = str(out_row.tyre_compound).upper()
                ordinal = {"SOFT": 0.0, "MEDIUM": 1.0, "HARD": 2.0}.get(compound, np.nan)
                age = pd.to_numeric(out_row.tyre_age_laps, errors="coerce")
                stint_index = pd.to_numeric(out_row.stint_lap_index, errors="coerce")
                fresh_value = str(out_row.fresh_tyre).strip().lower()
                fresh = 1.0 if fresh_value in {"true", "1", "yes"} else (
                    0.0 if fresh_value in {"false", "0", "no"} else np.nan
                )
                temperature = pd.to_numeric(out_row.track_temp_asof, errors="coerce")
                expected_ctx_step2 = np.asarray(
                    [
                        age + 2 if pd.notna(age) else np.nan,
                        stint_index + 2 if pd.notna(stint_index) else np.nan,
                        ordinal,
                        float(compound == "SOFT"),
                        float(compound == "MEDIUM"),
                        float(compound == "HARD"),
                        fresh,
                        float(int(pit_out) + 2),
                        1.0,
                        temperature,
                    ],
                    dtype=float,
                )
                if not np.allclose(
                    ctx_step2[row],
                    expected_ctx_step2,
                    rtol=0,
                    atol=1e-12,
                    equal_nan=True,
                ):
                    errors.append(f"{season} rollout {item.event_id} step-2 context is not projected from out-lap data")
                    continue
                checked += 1
    return not errors, "; ".join(errors[:8]) if errors else f"All {checked} included rollout histories end before pit-in, and step-2 contexts recompute from out-lap data only."


def _audit_circuit_priors() -> tuple[bool, str]:
    season = "2024"
    prior_laps = pd.read_csv(PROCESSED / "canonical_laps_2023.csv", usecols=["race_id", "circuit_id"])
    race_circuit = prior_laps.dropna().drop_duplicates("race_id").set_index("race_id")["circuit_id"].to_dict()
    prior_events = pd.read_csv(
        PROCESSED / "rebound_events_2023.csv",
        usecols=["race_id", "target_evaluable", "target_pace_delta"],
    )
    prior_events["circuit_id"] = prior_events["race_id"].map(race_circuit)
    prior_events["_delta"] = pd.to_numeric(prior_events["target_pace_delta"], errors="coerce")
    valid = prior_events.loc[
        prior_events["target_evaluable"].map(_truth)
        & prior_events["_delta"].notna()
        & prior_events["circuit_id"].notna()
    ]
    expected = valid.groupby("circuit_id")["_delta"].agg(["count", "median"])
    features = pd.read_csv(PROCESSED / f"rebound_features_{season}.csv")
    for row in features.head(20).itertuples(index=False):
        prior = expected.loc[row.circuit_id] if row.circuit_id in expected.index else None
        count = int(prior["count"]) if prior is not None else 0
        median = float(prior["median"]) if prior is not None else np.nan
        actual_count = pd.to_numeric(row.circuit_prior_n, errors="coerce")
        actual_median = pd.to_numeric(row.circuit_prior_median_delta, errors="coerce")
        if actual_count != count or not (
            (pd.isna(median) and pd.isna(actual_median))
            or np.isclose(median, actual_median, rtol=0, atol=1e-12)
        ):
            return False, f"Circuit prior mismatch for {row.event_id}; expected previous-season only."
    return True, "20 sampled 2024 event rows match circuit priors recomputed from 2023 events only."


def _audit_race_context() -> tuple[bool, str]:
    season = "2024"
    events = pd.read_csv(PROCESSED / f"rebound_events_{season}.csv")
    laps = pd.read_csv(
        PROCESSED / f"canonical_laps_{season}.csv",
        usecols=["race_id", "driver_id", "lap_number", "lap_end_time"],
    )
    lap_end = {
        (str(row.race_id), str(row.driver_id), int(row.lap_number)): pd.to_numeric(row.lap_end_time, errors="coerce")
        for row in laps.itertuples(index=False)
    }
    features = pd.read_csv(PROCESSED / f"rebound_features_{season}.csv")
    checked = 0
    for event in events.head(20).to_dict(orient="records"):
        cutoff = pd.to_numeric(event.get("prediction_session_time"), errors="coerce")
        contributors = []
        if pd.notna(cutoff):
            for other in events.to_dict(orient="records"):
                if (
                    other["event_id"] == event["event_id"]
                    or str(other["race_id"]) != str(event["race_id"])
                    or not _truth(other["target_evaluable"])
                ):
                    continue
                delta = pd.to_numeric(other["target_pace_delta"], errors="coerce")
                out_lap = pd.to_numeric(other["pit_out_lap"], errors="coerce")
                if pd.isna(delta) or pd.isna(out_lap):
                    continue
                end = lap_end.get(
                    (str(other["race_id"]), str(other["driver_id"]), int(out_lap) + 2),
                    np.nan,
                )
                if pd.notna(end) and end < cutoff:
                    contributors.append(float(delta))
        actual = features.loc[features["event_id"].eq(event["event_id"])].iloc[0]
        actual_n = int(pd.to_numeric(actual["race_ctx_n"], errors="coerce"))
        actual_median = pd.to_numeric(actual["race_ctx_median_delta"], errors="coerce")
        expected_median = float(np.median(contributors)) if contributors else np.nan
        if actual_n != len(contributors) or not (
            (pd.isna(expected_median) and pd.isna(actual_median))
            or np.isclose(expected_median, actual_median, rtol=0, atol=1e-12)
        ):
            return False, f"Race context mismatch for {event['event_id']}; expected only earlier-completed target windows."
        checked += 1
    return checked == 20, f"{checked} sampled 2024 events use only same-race targets completed before prediction time."


def _prereg_2026_commit_timestamp() -> datetime:
    try:
        result = subprocess.run(
            ["git", "show", "-s", "--format=%cI", "prereg-2026"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
        timestamp = datetime.fromisoformat(result.stdout.strip())
    except (OSError, subprocess.CalledProcessError, ValueError) as exc:
        detail = getattr(exc, "stderr", "") or str(exc)
        raise ValueError(f"Unable to read prereg-2026 commit timestamp: {detail.strip()}") from exc
    if timestamp.tzinfo is None:
        raise ValueError("prereg-2026 commit timestamp has no timezone.")
    return timestamp.astimezone(timezone.utc)


def _audit_holdout_guards() -> tuple[bool, str]:
    marker = "data" + "/holdout"
    guard_files = {
        (ROOT / "src" / "data" / "download.py").resolve(),
        (ROOT / "src" / "validation" / "audit.py").resolve(),
    }
    offending = []
    for path in (ROOT / "src").rglob("*.py"):
        normalized = path.read_text(encoding="utf-8").replace("\\", "/")
        guarded_normalizer = (
            path.name == "normalize.py"
            and path.parent.name == "data"
            and "authorized_2026 = season in HOLDOUT_SEASONS and authorize_holdout" in normalized
            and "season in HOLDOUT_SEASONS and not authorize_holdout" in normalized
            and 'Path(config.get("holdout_dir", "data/holdout"))' in normalized
        )
        if (
            marker in normalized
            and path.resolve() not in guard_files
            and not guarded_normalizer
        ):
            offending.append(str(path.relative_to(ROOT)))
    if marker in (ROOT / "run_pipeline.py").read_text(encoding="utf-8") if (ROOT / "run_pipeline.py").exists() else False:
        offending.append("run_pipeline.py")
    for path in MANIFESTS.iterdir():
        if not path.is_file() or path.name in {"download_manifest.csv", "holdout_access_log.csv"}:
            continue
        text = path.read_text(encoding="utf-8", errors="replace").replace("\\", "/")
        if marker in text:
            offending.append(f"manifest {path.name} references the sealed directory")
    download_manifest = MANIFESTS / "download_manifest.csv"
    if download_manifest.is_file():
        rows = pd.read_csv(download_manifest, usecols=["season", "local_path"])
        development_paths = rows.loc[rows["season"].astype(str).isin(SEASONS), "local_path"].fillna("").astype(str)
        if development_paths.str.replace("\\", "/", regex=False).str.contains(marker).any():
            offending.append("download manifest has a holdout path in development-season rows")
    access_log = MANIFESTS / "holdout_access_log.csv"
    access_log_detail = "Holdout access log: 0 entries."
    access_summary = "No holdout inputs were accessed."
    if access_log.exists():
        entries = pd.read_csv(access_log, dtype=str, keep_default_na=False)
        required = {"timestamp_utc", "seasons", "stages", "authorization"}
        missing = sorted(required - set(entries.columns))
        if missing:
            offending.append(f"holdout access log is missing columns: {missing}")
            access_log_detail = f"Holdout access log has invalid schema: {missing}."
        else:
            prereg_timestamp = None
            if not entries.empty:
                try:
                    prereg_timestamp = _prereg_2026_commit_timestamp()
                except ValueError as exc:
                    offending.append(str(exc))
            entry_details = []
            for index, row in entries.iterrows():
                timestamp_text = row["timestamp_utc"].strip()
                seasons = [value.strip() for value in row["seasons"].split(",") if value.strip()]
                stages = [value.strip() for value in row["stages"].split(",") if value.strip()]
                authorization = row["authorization"].strip()
                command = ["python", "run_pipeline.py"]
                if stages:
                    command.extend(["--stages", *stages])
                if seasons:
                    command.extend(["--seasons", *seasons])
                if authorization:
                    command.append(authorization)
                entry_details.append(f"{timestamp_text}: {' '.join(command)}")

                reasons = []
                if authorization != "--authorize-holdout":
                    reasons.append("missing --authorize-holdout")
                if "2026" not in seasons:
                    reasons.append("does not identify season 2026")
                try:
                    timestamp = datetime.fromisoformat(
                        timestamp_text.replace("Z", "+00:00")
                    )
                    if timestamp.tzinfo is None:
                        reasons.append("timestamp has no timezone")
                    elif (
                        prereg_timestamp is not None
                        and timestamp.astimezone(timezone.utc) <= prereg_timestamp
                    ):
                        reasons.append("timestamp is not after prereg-2026")
                except ValueError:
                    reasons.append("timestamp is invalid")
                if reasons:
                    offending.append(
                        f"holdout access log entry {index + 1}: {', '.join(reasons)}"
                    )

            count = len(entries)
            if count:
                access_summary = (
                    "Logged holdout access is authorized and after prereg-2026."
                )
            prereg_text = (
                prereg_timestamp.isoformat()
                if prereg_timestamp is not None
                else "unverified"
            )
            access_log_detail = (
                f"Holdout access log: {count} entr{'y' if count == 1 else 'ies'}; "
                f"prereg-2026={prereg_text}; "
                + ("; ".join(entry_details) if entry_details else "no entries")
            )
    detail = "; ".join(
        [*offending, access_log_detail]
        if offending
        else [
            f"{access_summary} Sealed-path references are limited to explicitly guarded pipeline code and manifests.",
            access_log_detail,
        ]
    )
    return not offending, detail


def _audit_raw_checksums() -> tuple[bool, str]:
    manifest_path = MANIFESTS / "download_manifest.csv"
    manifest = pd.read_csv(
        manifest_path,
        usecols=["season", "local_path", "sha256", "download_status"],
    )
    manifest = manifest.loc[manifest["season"].astype(str).isin(SEASONS)]
    unavailable = int(manifest["download_status"].astype(str).ne("downloaded").sum())
    manifest = manifest.loc[manifest["download_status"].astype(str).eq("downloaded")]
    errors = []
    checked = 0
    raw_root = (ROOT / "data" / "raw").resolve()
    for row in manifest.itertuples(index=False):
        relative = Path(str(row.local_path))
        path = (ROOT / relative).resolve()
        if raw_root not in path.parents:
            errors.append(f"manifest path is outside data/raw: {row.local_path}")
            continue
        if not path.is_file():
            errors.append(f"missing raw file: {row.local_path}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest.lower() != str(row.sha256).lower():
            errors.append(f"SHA-256 mismatch: {row.local_path}")
        checked += 1
    return not errors, "; ".join(errors[:8]) if errors else f"All {checked} downloaded raw files for 2023-2025 match SHA-256; {unavailable} explicitly unavailable entries skipped; sealed 2026 excluded."


def _run_check(
    results: list[tuple[str, bool, str]],
    name: str,
    check: Callable[[], tuple[bool, str]],
) -> None:
    try:
        passed, detail = check()
    except (OSError, ValueError, KeyError, IndexError, AssertionError, pd.errors.ParserError) as exc:
        passed, detail = False, f"{type(exc).__name__}: {exc}"
    results.append((name, bool(passed), detail))


def run_audit() -> list[tuple[str, bool, str]]:
    results: list[tuple[str, bool, str]] = []
    _run_check(
        results,
        "1. Split and fold race disjointness",
        lambda: check_split_manifest(json.loads(SPLIT_PATH.read_text(encoding="utf-8"))),
    )
    schema = _schema()
    _run_check(results, "2. Target columns excluded from inputs", lambda: _audit_target_features(schema))
    _run_check(results, "3. Feature and schema column order", lambda: _audit_schema_order(schema))
    _run_check(results, "4. Event identifier referential integrity", _audit_event_ids)
    _run_check(results, "5. Sequence timing and pit-jump integrity", _audit_sequences)
    _run_check(results, "6. Rollout cutoff and future-time integrity", lambda: _audit_rollouts(schema))
    _run_check(results, "7. Previous-season circuit priors", _audit_circuit_priors)
    _run_check(results, "8. Time-bounded race context", _audit_race_context)
    _run_check(results, "9. Sealed holdout access guards", _audit_holdout_guards)
    _run_check(results, "10. Raw SHA-256 integrity", _audit_raw_checksums)
    lines = [
        "# REBOUND Leakage and Integrity Audit",
        "",
        "| Check | Result | Detail |",
        "|---|---|---|",
    ]
    for name, passed, detail in results:
        lines.append(f"| {name} | {'PASS' if passed else 'FAIL'} | {detail.replace('|', '\\|')} |")
    AUDIT_REPORT.parent.mkdir(parents=True, exist_ok=True)
    AUDIT_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"\n{sum(result for _, result, _ in results)}/{len(results)} checks passed.")
    return results


if __name__ == "__main__":
    sys.exit(0 if all(passed for _, passed, _ in run_audit()) else 1)
