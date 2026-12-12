"""Selective raw data downloader for REBOUND Phase 02.

Downloads only verified Race-session JSON files listed in
`data/manifests/repository_inventory.csv` from pinned TracingInsights commits.
Prefers combined `session_laptimes.json` where available and falls back to
individual `<DRV>/laptimes.json` files when absent (e.g. 2025), without
duplicating lap representations. Supports atomic writes, SHA-256 verification,
JSON/schema validation, rate-limit handling, retries, and resume.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time
from typing import Any

import requests
from requests.adapters import HTTPAdapter


MANIFEST_FIELDNAMES: tuple[str, ...] = (
    "season",
    "race",
    "session_type",
    "file_type",
    "repository",
    "source_url",
    "commit_sha",
    "local_path",
    "download_timestamp",
    "file_size",
    "sha256",
    "download_status",
    "retry_count",
    "error_message",
)

REQUIRED_FIELDS_BY_TYPE: dict[str, set[str]] = {
    "session_laptimes": {
        "lap",
        "time",
        "compound",
        "stint",
        "life",
        "fresh",
        "pin",
        "pout",
        "status",
        "drv",
        "sesT",
        "lST",
        "lSD",
        "iacc",
        "del",
        "ff1G",
    },
    "driver_laptimes": {
        "lap",
        "time",
        "compound",
        "stint",
        "life",
        "fresh",
        "pin",
        "pout",
        "status",
        "drv",
        "sesT",
        "lST",
        "lSD",
        "iacc",
        "del",
        "ff1G",
    },
    "weather": {"wT", "wAT", "wTT", "wH", "wP", "wR", "wWD", "wWS"},
    "rcm": {"time", "cat", "msg", "flag", "scope", "lap"},
    "drivers": {"drivers"},
    "session_info": {
        "t0_date",
        "session_start_time",
        "total_laps",
        "track_status",
        "session_status",
        "session_info",
    },
}


@dataclass(frozen=True)
class DownloadTask:
    """Single file download or availability-tracking unit."""

    season: str
    race: str
    session_type: str
    driver: str
    file_type: str
    repository: str
    source_url: str
    commit_sha: str
    repository_path: str
    local_path: Path
    available: bool
    is_holdout: bool


def load_config(config_path: Path) -> dict[str, Any]:
    """Load downloader configuration JSON."""
    with config_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_inventory(inventory_csv: Path) -> list[dict[str, str]]:
    """Load rows from `repository_inventory.csv`."""
    with inventory_csv.open("r", newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def load_existing_manifest(manifest_csv: Path) -> dict[str, dict[str, str]]:
    """Load existing download manifest keyed by normalized local_path (or season/race/path)."""
    if not manifest_csv.exists():
        return {}
    entries: dict[str, dict[str, str]] = {}
    with manifest_csv.open("r", newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            key = _manifest_key(row["season"], row["race"], row["file_type"], row["local_path"])
            entries[key] = row
    return entries


def _manifest_key(season: str, race: str, file_type: str, local_path: str) -> str:
    return f"{season}|{race}|{file_type}|{Path(local_path).as_posix()}"


def compute_sha256(data: bytes) -> str:
    """Compute hexadecimal SHA-256 digest for raw bytes."""
    return hashlib.sha256(data).hexdigest()


def _parse_bool(value: Any) -> bool:
    return str(value).strip().lower() == "true"


def build_download_plan(
    inventory_rows: list[dict[str, str]],
    config: dict[str, Any],
    seasons: list[str] | None = None,
    races: list[str] | None = None,
) -> list[DownloadTask]:
    """Build deterministic list of files to acquire based on inventory and strategy.

    Enforces `prefer_session_else_driver`: if `session_laptimes` is available
    for a (season, race), individual `driver_laptimes` are omitted to avoid
    duplicating lap records.
    """
    selected_seasons = set(seasons) if seasons else set(config["development_seasons"])
    selected_races = set(races) if races else None
    holdout_seasons = set(config.get("holdout_seasons", ["2026"]))
    session_file_types = set(config["session_file_types"])
    raw_dir = Path(config["raw_dir"])
    holdout_dir = Path(config["holdout_dir"])

    # Group inventory rows by (season, race) for race-level lap strategy decisions.
    by_race: dict[tuple[str, str], list[dict[str, str]]] = {}
    for row in inventory_rows:
        season = row["season"]
        race = row["race"]
        if season not in selected_seasons:
            continue
        if selected_races is not None and race not in selected_races:
            continue
        by_race.setdefault((season, race), []).append(row)

    tasks: list[DownloadTask] = []
    for (season, race) in sorted(by_race):
        rows = by_race[(season, race)]
        is_holdout = season in holdout_seasons
        season_root = (holdout_dir / season) if is_holdout else (raw_dir / season)

        has_session_laps = any(
            r["file_type"] == "session_laptimes" and _parse_bool(r["available"]) for r in rows
        )

        for row in rows:
            ftype = row["file_type"]
            available = _parse_bool(row["available"])

            if ftype == "session_laptimes":
                if not available:
                    # Record unavailability transparently only when falling back;
                    # still include in manifest if configured or let driver_laptimes handle laps.
                    tasks.append(_row_to_task(row, season_root, is_holdout))
                    continue
                tasks.append(_row_to_task(row, season_root, is_holdout))
            elif ftype == "driver_laptimes":
                if has_session_laps:
                    # Do not download both session and per-driver lap files.
                    continue
                tasks.append(_row_to_task(row, season_root, is_holdout))
            elif ftype in session_file_types:
                tasks.append(_row_to_task(row, season_root, is_holdout))

    return tasks


def _row_to_task(row: dict[str, str], season_root: Path, is_holdout: bool) -> DownloadTask:
    repo_path = row["repository_path"]
    local_path = season_root / Path(repo_path)
    return DownloadTask(
        season=row["season"],
        race=row["race"],
        session_type=row["session_type"],
        driver=row.get("driver", ""),
        file_type=row["file_type"],
        repository=row["repository"],
        source_url=row["raw_file_url"],
        commit_sha=row["commit_sha"],
        repository_path=repo_path,
        local_path=local_path,
        available=_parse_bool(row["available"]),
        is_holdout=is_holdout,
    )


def validate_json_bytes(
    raw_bytes: bytes,
    task: DownloadTask,
    min_size_map: dict[str, int],
) -> tuple[bool, str]:
    """Validate downloaded JSON bytes structurally without computing targets.

    Checks byte length, UTF-8 JSON decoding, non-empty record lists, required
    fields, and session/season ownership metadata.
    """
    min_bytes = min_size_map.get(task.file_type, 10)
    if len(raw_bytes) < min_bytes:
        return False, f"file_too_small:{len(raw_bytes)}<{min_bytes}"

    try:
        payload = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        return False, f"invalid_json:{exc}"

    if not isinstance(payload, dict):
        return False, f"unexpected_top_type:{type(payload).__name__}"

    required = REQUIRED_FIELDS_BY_TYPE.get(task.file_type, set())
    missing_keys = sorted(required - set(payload.keys()))
    if missing_keys:
        return False, f"missing_keys:{','.join(missing_keys)}"

    if task.file_type in ("session_laptimes", "driver_laptimes"):
        return _validate_laptimes_payload(payload, task)
    if task.file_type in ("weather", "rcm"):
        return _validate_columnar_payload(payload, task.file_type)
    if task.file_type == "drivers":
        return _validate_drivers_payload(payload)
    if task.file_type == "session_info":
        return _validate_session_info_payload(payload, task)
    return True, ""


def _validate_laptimes_payload(payload: dict[str, Any], task: DownloadTask) -> tuple[bool, str]:
    laps = payload.get("lap")
    if not isinstance(laps, list) or len(laps) == 0:
        return False, "empty_lap_records"

    expected_len = len(laps)
    for key, values in payload.items():
        if not isinstance(values, list) or len(values) != expected_len:
            return False, f"column_length_mismatch:{key}"

    # Verify records belong to the expected season via calendar lap-start date prefix.
    lsd_values = [v for v in payload.get("lSD", []) if isinstance(v, str) and v not in ("", "None")]
    if not lsd_values:
        return False, "missing_lSD_timestamps"
    if not any(v.startswith(f"{task.season}-") for v in lsd_values[:10]):
        return False, f"season_mismatch_lSD:{lsd_values[0][:10]}"

    # For single-driver files, verify the driver code matches the folder name.
    if task.file_type == "driver_laptimes" and task.driver:
        drivers_in_file = {str(d) for d in payload.get("drv", []) if d not in (None, "None", "")}
        if task.driver not in drivers_in_file:
            return False, f"driver_mismatch:expected_{task.driver}_got_{sorted(drivers_in_file)}"

    return True, ""


def _validate_columnar_payload(payload: dict[str, Any], file_type: str) -> tuple[bool, str]:
    list_lengths = {len(v) for v in payload.values() if isinstance(v, list)}
    if len(list_lengths) != 1:
        return False, f"inconsistent_column_lengths:{file_type}"
    length = next(iter(list_lengths))
    if length == 0:
        return False, f"empty_records:{file_type}"
    return True, ""


def _validate_drivers_payload(payload: dict[str, Any]) -> tuple[bool, str]:
    drivers = payload.get("drivers")
    if not isinstance(drivers, list) or len(drivers) == 0:
        return False, "empty_drivers_list"
    first = drivers[0]
    if not isinstance(first, dict) or not {"driver", "team"}.issubset(first.keys()):
        return False, "invalid_driver_entry_keys"
    return True, ""


def _validate_session_info_payload(payload: dict[str, Any], task: DownloadTask) -> tuple[bool, str]:
    info = payload.get("session_info")
    if not isinstance(info, dict):
        return False, "missing_session_info_dict"

    session_type = str(info.get("Type") or info.get("Name") or "")
    if session_type.lower() != "race":
        return False, f"wrong_session_type:{session_type}"

    start_date = str(info.get("StartDate") or payload.get("t0_date") or "")
    if not start_date.startswith(f"{task.season}-"):
        return False, f"season_mismatch_session_info:{start_date[:10]}"

    return True, ""


def create_http_session(pool_size: int = 16) -> requests.Session:
    """Create a pooled HTTP session for downloading raw repository files."""
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "REBOUND-Downloader/1.0"})
    return session


def _compute_rate_limit_wait(response: requests.Response, attempt: int, base: float, cap: float) -> float:
    retry_after = response.headers.get("Retry-After")
    if retry_after and retry_after.isdigit():
        return min(float(retry_after), cap)
    remaining = response.headers.get("X-RateLimit-Remaining")
    reset_ts = response.headers.get("X-RateLimit-Reset")
    if remaining == "0" and reset_ts and reset_ts.isdigit():
        delta = max(1.0, float(int(reset_ts) - int(time.time()) + 1))
        return min(delta, cap)
    return min(base * (2**attempt), cap)


def atomic_write_bytes(dest_path: Path, raw_bytes: bytes) -> None:
    """Atomically write exact bytes to `dest_path` using a same-directory temp file."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_name = f".{dest_path.name}.tmp.{os.getpid()}.{hash(dest_path) & 0xFFFF}"
    tmp_path = dest_path.parent / tmp_name
    try:
        with tmp_path.open("wb") as handle:
            handle.write(raw_bytes)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, dest_path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def execute_task(
    session: requests.Session,
    task: DownloadTask,
    existing_entry: dict[str, str] | None,
    config: dict[str, Any],
    force: bool = False,
) -> dict[str, str]:
    """Execute one download task with resume checking, retries, validation, and atomic write."""
    now_iso = datetime.now(timezone.utc).isoformat()
    min_size_map: dict[str, int] = config["validation"]["min_file_size_bytes"]
    local_posix = task.local_path.as_posix()

    if not task.available or not task.source_url:
        return {
            "season": task.season,
            "race": task.race,
            "session_type": task.session_type,
            "file_type": task.file_type,
            "repository": task.repository,
            "source_url": task.source_url,
            "commit_sha": task.commit_sha,
            "local_path": local_posix,
            "download_timestamp": now_iso,
            "file_size": "0",
            "sha256": "",
            "download_status": "unavailable",
            "retry_count": "0",
            "error_message": "not_available_in_audited_repository",
        }

    # Resume check: skip download if local file exists, passes validation, and matches checksum.
    if not force and task.local_path.exists():
        existing_bytes = task.local_path.read_bytes()
        valid, err = validate_json_bytes(existing_bytes, task, min_size_map)
        digest = compute_sha256(existing_bytes)
        expected_sha = existing_entry.get("sha256", "") if existing_entry else ""
        if valid and (not expected_sha or expected_sha == digest):
            prev_ts = existing_entry.get("download_timestamp", now_iso) if existing_entry else now_iso
            return {
                "season": task.season,
                "race": task.race,
                "session_type": task.session_type,
                "file_type": task.file_type,
                "repository": task.repository,
                "source_url": task.source_url,
                "commit_sha": task.commit_sha,
                "local_path": local_posix,
                "download_timestamp": prev_ts,
                "file_size": str(len(existing_bytes)),
                "sha256": digest,
                "download_status": "skipped_validated",
                "retry_count": "0",
                "error_message": "",
            }

    req_cfg = config["request"]
    timeout_s = float(req_cfg["timeout_seconds"])
    max_retries = int(req_cfg["max_retries"])
    base_s = float(req_cfg["backoff_base_seconds"])
    cap_s = float(req_cfg["max_backoff_seconds"])

    last_error = ""
    retries_used = 0

    for attempt in range(max_retries + 1):
        try:
            response = session.get(task.source_url, timeout=timeout_s)
            if response.status_code == 200:
                raw_bytes = response.content
                valid, val_err = validate_json_bytes(raw_bytes, task, min_size_map)
                if not valid:
                    last_error = f"validation_failed:{val_err}"
                    if attempt < max_retries:
                        retries_used += 1
                        time.sleep(min(base_s * (2**attempt), cap_s))
                        continue
                    break

                atomic_write_bytes(task.local_path, raw_bytes)
                digest = compute_sha256(raw_bytes)
                return {
                    "season": task.season,
                    "race": task.race,
                    "session_type": task.session_type,
                    "file_type": task.file_type,
                    "repository": task.repository,
                    "source_url": task.source_url,
                    "commit_sha": task.commit_sha,
                    "local_path": local_posix,
                    "download_timestamp": datetime.now(timezone.utc).isoformat(),
                    "file_size": str(len(raw_bytes)),
                    "sha256": digest,
                    "download_status": "downloaded",
                    "retry_count": str(retries_used),
                    "error_message": "",
                }

            last_error = f"http_{response.status_code}"
            if response.status_code in (403, 429, 500, 502, 503, 504) and attempt < max_retries:
                retries_used += 1
                wait_s = _compute_rate_limit_wait(response, attempt, base_s, cap_s)
                time.sleep(wait_s)
                continue
            break

        except requests.RequestException as exc:
            last_error = f"request_error:{type(exc).__name__}"
            if attempt < max_retries:
                retries_used += 1
                time.sleep(min(base_s * (2**attempt), cap_s))
                continue
            break

    return {
        "season": task.season,
        "race": task.race,
        "session_type": task.session_type,
        "file_type": task.file_type,
        "repository": task.repository,
        "source_url": task.source_url,
        "commit_sha": task.commit_sha,
        "local_path": local_posix,
        "download_timestamp": datetime.now(timezone.utc).isoformat(),
        "file_size": "0",
        "sha256": "",
        "download_status": "failed",
        "retry_count": str(retries_used),
        "error_message": last_error,
    }


def merge_manifest_rows(
    existing: dict[str, dict[str, str]],
    new_rows: list[dict[str, str]],
) -> list[dict[str, str]]:
    """Merge new task results into the persistent manifest dictionary."""
    merged = dict(existing)
    for row in new_rows:
        key = _manifest_key(row["season"], row["race"], row["file_type"], row["local_path"])
        merged[key] = row
    return sorted(
        merged.values(),
        key=lambda r: (r["season"], r["race"], r["file_type"], r["local_path"]),
    )


def write_manifest_csv(rows: list[dict[str, str]], manifest_csv: Path) -> None:
    """Write download manifest atomically."""
    manifest_csv.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_csv.with_suffix(".csv.tmp")
    with tmp_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(MANIFEST_FIELDNAMES))
        writer.writeheader()
        writer.writerows(rows)
    os.replace(tmp_path, manifest_csv)


def append_failed_log(rows: list[dict[str, str]], failed_log: Path) -> None:
    """Write failed download records to a dedicated log file."""
    failed_rows = [r for r in rows if r["download_status"] == "failed"]
    failed_log.parent.mkdir(parents=True, exist_ok=True)
    if not failed_rows:
        return
    with failed_log.open("a", encoding="utf-8") as handle:
        for row in failed_rows:
            handle.write(
                f"{row['download_timestamp']} | {row['season']} | {row['race']} | "
                f"{row['file_type']} | {row['source_url']} | retries={row['retry_count']} | "
                f"error={row['error_message']}\n"
            )


def run_download(
    config: dict[str, Any],
    seasons: list[str] | None = None,
    races: list[str] | None = None,
    force: bool = False,
    max_workers: int | None = None,
) -> list[dict[str, str]]:
    """Run selective download for the specified seasons/races and update manifests."""
    inventory_rows = load_inventory(Path(config["inventory_csv"]))
    manifest_path = Path(config["manifest_csv"])
    existing_manifest = load_existing_manifest(manifest_path)

    tasks = build_download_plan(inventory_rows, config, seasons=seasons, races=races)
    if not tasks:
        print("No matching tasks found for the requested selection.")
        return []

    workers = max_workers or int(config["request"]["max_workers"])
    session = create_http_session(pool_size=max(workers * 2, 12))

    results: list[dict[str, str]] = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(
                execute_task,
                session,
                task,
                existing_manifest.get(
                    _manifest_key(task.season, task.race, task.file_type, task.local_path.as_posix())
                ),
                config,
                force,
            ): task
            for task in tasks
        }
        for future in as_completed(futures):
            results.append(future.result())

    merged_rows = merge_manifest_rows(existing_manifest, results)
    write_manifest_csv(merged_rows, manifest_path)
    append_failed_log(results, Path(config["failed_log"]))

    return results


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the selective downloader."""
    parser = argparse.ArgumentParser(description="REBOUND Phase 02 selective raw data downloader.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/download_config.json"),
        help="Path to download configuration JSON.",
    )
    parser.add_argument(
        "--seasons",
        nargs="+",
        default=None,
        help="Seasons to download (e.g. 2023 2024 2025). Overrides --all-dev.",
    )
    parser.add_argument(
        "--races",
        nargs="+",
        default=None,
        help="Specific Grand Prix names to download (e.g. 'Bahrain Grand Prix').",
    )
    parser.add_argument(
        "--all-dev",
        action="store_true",
        help="Download all configured development seasons (2023-2025).",
    )
    parser.add_argument(
        "--include-holdout",
        action="store_true",
        help="Also include configured holdout seasons (2026 -> data/holdout/2026).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download files even if already present and validated.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Override concurrent worker count from config.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entrypoint for Phase 02 selective raw data acquisition."""
    args = parse_args()
    config = load_config(args.config)

    if args.seasons:
        seasons = list(args.seasons)
    elif args.all_dev:
        seasons = list(config["development_seasons"])
    else:
        seasons = list(config["development_seasons"])

    if args.include_holdout:
        for hs in config.get("holdout_seasons", []):
            if hs not in seasons:
                seasons.append(hs)

    print(f"Starting REBOUND download for seasons={seasons}, races={args.races or 'ALL'}...")
    results = run_download(
        config=config,
        seasons=seasons,
        races=args.races,
        force=args.force,
        max_workers=args.max_workers,
    )

    counts: dict[str, int] = {}
    total_bytes = 0
    for r in results:
        st = r["download_status"]
        counts[st] = counts.get(st, 0) + 1
        total_bytes += int(r["file_size"] or 0)

    print(f"Completed {len(results)} task(s): {counts}, total_bytes={total_bytes}")


if __name__ == "__main__":
    main()
