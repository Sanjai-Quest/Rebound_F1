"""Rebuild REBOUND data products through explicit, reproducible stages."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
MANIFESTS = ROOT / "data" / "manifests"
STAGES = ("download", "normalize", "clean", "extract", "features", "audit")
DEVELOPMENT_SEASONS = ("2023", "2024", "2025")


def _verify_raw_inputs() -> int:
    manifest_path = MANIFESTS / "download_manifest.csv"
    manifest = pd.read_csv(
        manifest_path,
        usecols=["season", "local_path", "sha256", "download_status"],
    )
    manifest = manifest.loc[manifest["season"].astype(str).isin(DEVELOPMENT_SEASONS)]
    unavailable = int(manifest["download_status"].astype(str).ne("downloaded").sum())
    manifest = manifest.loc[manifest["download_status"].astype(str).eq("downloaded")]
    raw_root = (ROOT / "data" / "raw").resolve()
    checked = 0
    for row in manifest.itertuples(index=False):
        relative = Path(str(row.local_path))
        path = (ROOT / relative).resolve()
        if raw_root not in path.parents:
            raise ValueError(f"Raw manifest path escapes data/raw: {row.local_path}")
        if not path.is_file():
            raise FileNotFoundError(f"Raw input is missing: {row.local_path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest.lower() != str(row.sha256).lower():
            raise ValueError(f"Raw input checksum mismatch: {row.local_path}")
        checked += 1
    print(
        f"Verified {checked} downloaded 2023-2025 raw files; "
        f"skipped {unavailable} explicitly unavailable entries. No downloads or raw writes were performed."
    )
    return checked


def _append_holdout_authorization(stages: list[str], seasons: list[str]) -> None:
    log_path = MANIFESTS / "holdout_access_log.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    exists = log_path.exists()
    with log_path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["timestamp_utc", "seasons", "stages", "authorization"])
        if not exists:
            writer.writeheader()
        writer.writerow(
            {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "seasons": ",".join(seasons),
                "stages": ",".join(stages),
                "authorization": "--authorize-holdout",
            }
        )


def _run_module(
    module: str,
    seasons: list[str] | None = None,
    authorize_holdout: bool = False,
) -> None:
    command = [sys.executable, "-m", module]
    if seasons is not None:
        command.extend(["--seasons", *seasons])
    if authorize_holdout:
        command.append("--authorize-holdout")
    subprocess.run(command, cwd=ROOT, check=True)


def _write_stage_times(seasons: list[str], timings: dict[str, float]) -> None:
    MANIFESTS.mkdir(parents=True, exist_ok=True)
    filename = "pipeline_stage_times_2026.json" if "2026" in seasons else "pipeline_stage_times.json"
    (MANIFESTS / filename).write_text(
        json.dumps(
            {
                "seasons": seasons,
                "stage_seconds": timings,
                "raw_policy": "download stage verifies existing 2023–2025 hashes; no network or data/raw writes",
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


def run_pipeline(
    stages: list[str],
    seasons: list[str],
    authorize_holdout: bool = False,
) -> dict[str, float]:
    if "2026" in seasons and not authorize_holdout:
        raise ValueError("Season 2026 requires --authorize-holdout.")
    if "2026" in seasons and "download" in stages:
        raise ValueError("Download 2026 separately with `python -m src.data.download --include-holdout`.")
    timings: dict[str, float] = {}
    for stage in stages:
        started = time.perf_counter()
        try:
            if stage == "download":
                _verify_raw_inputs()
            elif stage == "normalize":
                _run_module("src.data.normalize", seasons, authorize_holdout and "2026" in seasons)
            elif stage == "clean":
                _run_module("src.data.clean", seasons, authorize_holdout and "2026" in seasons)
            elif stage == "extract":
                _run_module("src.data.extract_events", seasons, authorize_holdout and "2026" in seasons)
            elif stage == "features":
                _run_module("src.data.build_features", seasons, authorize_holdout and "2026" in seasons)
                _run_module("src.validation.manifests", seasons, authorize_holdout and "2026" in seasons)
            elif stage == "audit":
                _run_module("src.validation.audit")
        finally:
            timings[stage] = round(time.perf_counter() - started, 3)
            print(f"Stage {stage}: {timings[stage]:.3f} s")
            _write_stage_times(seasons, timings)
    return timings


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run REBOUND's data pipeline stages.")
    parser.add_argument("--stages", nargs="+", default=["all"])
    parser.add_argument("--seasons", nargs="+", default=list(DEVELOPMENT_SEASONS))
    parser.add_argument("--authorize-holdout", action="store_true")
    args = parser.parse_args(argv)
    valid_stages = set(STAGES) | {"all"}
    unknown_stages = set(args.stages) - valid_stages
    if unknown_stages:
        parser.error(f"Unknown stages: {sorted(unknown_stages)}")
    if "all" in args.stages:
        if len(args.stages) != 1:
            parser.error("'all' cannot be combined with individual stages.")
        args.stages = list(STAGES)
    else:
        requested = set(args.stages)
        args.stages = [stage for stage in STAGES if stage in requested]
    if not args.seasons or any(season not in (*DEVELOPMENT_SEASONS, "2026") for season in args.seasons):
        parser.error("Seasons must be selected from 2023, 2024, 2025, and 2026.")
    if "2026" in args.seasons and not args.authorize_holdout:
        parser.error("2026 is sealed; pass --authorize-holdout to record explicit authorization.")
    return args


def main() -> None:
    args = parse_args()
    if "2026" in args.seasons:
        print("WARNING: explicit holdout authorization was supplied; the access is being logged.")
        _append_holdout_authorization(args.stages, args.seasons)
    run_pipeline(args.stages, args.seasons, args.authorize_holdout)


if __name__ == "__main__":
    main()
