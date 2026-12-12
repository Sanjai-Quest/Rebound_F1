"""Repository inspection and data audit script for REBOUND Phase 01.

Inspects the four TracingInsights GitHub repositories (2023, 2024, 2025, 2026)
without cloning them, discovers Grand Prix and Race session structures, checks
relevant JSON file availability, verifies historical schemas (2023-2025 only),
and writes `data/manifests/repository_inventory.csv`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any
from urllib.parse import quote

import requests
from requests.adapters import HTTPAdapter


@dataclass(frozen=True)
class RepoSpec:
    """Configuration for a single season dataset repository."""

    season: str
    owner: str
    repo: str
    role: str

    @property
    def full_name(self) -> str:
        return f"{self.owner}/{self.repo}"


REPOSITORIES: tuple[RepoSpec, ...] = (
    RepoSpec(season="2023", owner="TracingInsights", repo="2023", role="initial_training"),
    RepoSpec(season="2024", owner="TracingInsights", repo="2024", role="validation"),
    RepoSpec(season="2025", owner="TracingInsights-Archive", repo="2025", role="backtesting"),
    RepoSpec(season="2026", owner="TracingInsights", repo="2026", role="holdout"),
)

HISTORICAL_SEASONS: frozenset[str] = frozenset({"2023", "2024", "2025"})
HOLDOUT_SEASONS: frozenset[str] = frozenset({"2026"})

# Candidate session-level files to check in every Race directory.
CANDIDATE_SESSION_FILES: tuple[tuple[str, str], ...] = (
    ("session_laptimes.json", "session_laptimes"),
    ("weather.json", "weather"),
    ("drivers.json", "drivers"),
    ("session_info.json", "session_info"),
    ("rcm.json", "rcm"),
    ("corners.json", "corners"),
    ("cor.json", "cor"),
    ("overtakes.json", "overtakes"),
)

# Directories and files explicitly excluded from Race dataset inventory.
EXCLUDED_SESSIONS: frozenset[str] = frozenset(
    {
        "Qualifying",
        "Sprint",
        "Sprint Qualifying",
        "Sprint Shootout",
        "Practice 1",
        "Practice 2",
        "Practice 3",
    }
)
EXCLUDED_TOP_DIRS: tuple[str, ...] = (".github", "cache", "images", "schemas", "sections", "fastf1_cache")


def create_http_session(pool_size: int = 16) -> requests.Session:
    """Create a requests Session configured with connection pooling and user agent."""
    session = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size)
    session.mount("https://", adapter)
    session.headers.update({"User-Agent": "REBOUND-Data-Audit/1.0"})
    return session


def get_json_with_retry(
    session: requests.Session,
    url: str,
    headers: dict[str, str] | None = None,
    timeout: int = 25,
    max_attempts: int = 4,
) -> tuple[int, Any | None, dict[str, str]]:
    """Fetch a JSON endpoint with retry/backoff for transient HTTP or rate-limit errors."""
    last_status = 0
    last_headers: dict[str, str] = {}
    for attempt in range(max_attempts):
        try:
            response = session.get(url, headers=headers, timeout=timeout)
            last_status = response.status_code
            last_headers = dict(response.headers)
            if response.status_code == 200:
                return 200, response.json(), last_headers
            if response.status_code in (403, 429, 500, 502, 503, 504):
                # Honor Retry-After if provided, otherwise exponential backoff.
                retry_after = response.headers.get("Retry-After")
                wait_seconds = float(retry_after) if retry_after and retry_after.isdigit() else 1.5 * (2**attempt)
                if attempt < max_attempts - 1:
                    time.sleep(min(wait_seconds, 15.0))
                    continue
            return response.status_code, None, last_headers
        except (requests.RequestException, ValueError):
            if attempt < max_attempts - 1:
                time.sleep(1.5 * (2**attempt))
                continue
            return last_status, None, last_headers
    return last_status, None, last_headers


def build_raw_url(spec: RepoSpec, commit_sha: str, repo_path: str) -> str:
    """Construct a pinned raw.githubusercontent.com URL for a repository file."""
    encoded_path = "/".join(quote(segment, safe="") for segment in repo_path.split("/"))
    return f"https://raw.githubusercontent.com/{spec.owner}/{spec.repo}/{commit_sha}/{encoded_path}"


def fetch_repo_metadata(session: requests.Session, spec: RepoSpec) -> dict[str, Any]:
    """Query GitHub REST API for repository metadata, commit SHA, and recursive tree status."""
    repo_url = f"https://api.github.com/repos/{spec.full_name}"
    status, repo_data, _ = get_json_with_retry(session, repo_url)
    if status != 200 or not isinstance(repo_data, dict):
        return {
            "season": spec.season,
            "repository": spec.full_name,
            "accessible": False,
            "api_status": status,
        }

    default_branch = repo_data.get("default_branch", "main")
    license_info = repo_data.get("license") or {}

    # Resolve HEAD commit SHA via web tree listing first to save REST API quota.
    tree_meta = list_directory_web(session, spec, default_branch, "")
    commit_sha = tree_meta.get("commit_sha", "")
    if not commit_sha:
        branch_url = f"https://api.github.com/repos/{spec.full_name}/branches/{default_branch}"
        b_status, b_data, _ = get_json_with_retry(session, branch_url)
        if b_status == 200 and isinstance(b_data, dict):
            commit_sha = (b_data.get("commit") or {}).get("sha", "")

    # Check whether GitHub's recursive git tree API succeeds or fails/truncates.
    recursive_status = None
    recursive_truncated = None
    recursive_entries = 0
    if commit_sha:
        rec_url = f"https://api.github.com/repos/{spec.full_name}/git/trees/{commit_sha}?recursive=1"
        rec_status, rec_data, _ = get_json_with_retry(session, rec_url, max_attempts=1)
        recursive_status = rec_status
        if rec_status == 200 and isinstance(rec_data, dict):
            recursive_truncated = bool(rec_data.get("truncated", False))
            recursive_entries = len(rec_data.get("tree", []))

    return {
        "season": spec.season,
        "repository": spec.full_name,
        "role": spec.role,
        "accessible": True,
        "api_status": status,
        "default_branch": default_branch,
        "commit_sha": commit_sha,
        "size_kb": repo_data.get("size"),
        "archived": repo_data.get("archived"),
        "pushed_at": repo_data.get("pushed_at"),
        "license_spdx": license_info.get("spdx_id"),
        "license_name": license_info.get("name"),
        "recursive_tree_status": recursive_status,
        "recursive_tree_truncated": recursive_truncated,
        "recursive_tree_entries": recursive_entries,
        "top_level_items": tree_meta.get("items", []),
    }


def list_directory_web(
    session: requests.Session,
    spec: RepoSpec,
    ref: str,
    repo_path: str,
) -> dict[str, Any]:
    """Fetch a single directory listing from GitHub's JSON tree route.

    Used for directory-level inspection when the repo-wide recursive tree API
    returns HTTP 500 or truncated results.
    """
    encoded_path = "/".join(quote(segment, safe="") for segment in repo_path.split("/") if segment)
    url = f"https://github.com/{spec.owner}/{spec.repo}/tree/{ref}"
    if encoded_path:
        url = f"{url}/{encoded_path}"

    status, data, _ = get_json_with_retry(session, url, headers={"Accept": "application/json"})
    if status != 200 or not isinstance(data, dict):
        return {"ok": False, "status": status, "commit_sha": "", "items": []}

    route = (data.get("payload") or {}).get("codeViewTreeRoute") or {}
    ref_info = route.get("refInfo") or {}
    tree = route.get("tree") or {}
    return {
        "ok": True,
        "status": 200,
        "commit_sha": ref_info.get("currentOid", ""),
        "items": tree.get("items", []),
    }


def is_grand_prix_dir(name: str) -> bool:
    """Return True if a top-level directory represents a Grand Prix weekend."""
    return name.endswith("Grand Prix")


def is_driver_dir(name: str) -> bool:
    """Return True if a Race subdirectory matches a 3-letter driver code."""
    return len(name) == 3 and name.isalpha() and name.isupper()


def inspect_driver_directory(
    session: requests.Session,
    spec: RepoSpec,
    commit_sha: str,
    race_name: str,
    driver_code: str,
) -> dict[str, Any]:
    """Inspect a single driver folder inside a Race directory, excluding telemetry and radio."""
    driver_path = f"{race_name}/Race/{driver_code}"
    listing = list_directory_web(session, spec, commit_sha, driver_path)
    if not listing["ok"]:
        return {
            "driver": driver_code,
            "ok": False,
            "status": listing["status"],
            "has_laptimes": False,
            "lap_filename": "laptimes.json",
            "other_non_tel_files": [],
            "tel_file_count": 0,
            "has_radio_dir": False,
        }

    items = listing["items"]
    files = [item["name"] for item in items if item.get("contentType") == "file"]
    dirs = [item["name"] for item in items if item.get("contentType") == "directory"]

    tel_files = [name for name in files if name.endswith("_tel.json")]
    non_tel_files = [name for name in files if not name.endswith("_tel.json")]
    has_laptimes = "laptimes.json" in non_tel_files
    other_non_tel = [name for name in non_tel_files if name != "laptimes.json"]

    return {
        "driver": driver_code,
        "ok": True,
        "status": 200,
        "has_laptimes": has_laptimes,
        "lap_filename": "laptimes.json",
        "other_non_tel_files": other_non_tel,
        "tel_file_count": len(tel_files),
        "has_radio_dir": "radio" in dirs,
    }


def audit_repository(
    session: requests.Session,
    spec: RepoSpec,
    max_workers: int = 8,
    check_driver_dirs: bool = True,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Audit one repository and return (summary_dict, inventory_rows)."""
    meta = fetch_repo_metadata(session, spec)
    if not meta.get("accessible"):
        return meta, []

    commit_sha = meta["commit_sha"]
    top_items = meta.pop("top_level_items", [])
    top_dirs = [item["name"] for item in top_items if item.get("contentType") == "directory"]
    top_files = [item["name"] for item in top_items if item.get("contentType") == "file"]

    gp_dirs = sorted(name for name in top_dirs if is_grand_prix_dir(name))
    testing_dirs = sorted(name for name in top_dirs if "Testing" in name)
    other_dirs = sorted(
        name for name in top_dirs if not is_grand_prix_dir(name) and "Testing" not in name
    )

    inventory_rows: list[dict[str, Any]] = []
    race_summaries: list[dict[str, Any]] = []

    # Step 1: List sessions inside every Grand Prix directory.
    gp_listings: dict[str, dict[str, Any]] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(list_directory_web, session, spec, commit_sha, gp): gp
            for gp in gp_dirs
        }
        for future in as_completed(futures):
            gp = futures[future]
            gp_listings[gp] = future.result()

    # Step 2: List Race directory contents for every Grand Prix that has a Race session.
    race_dir_listings: dict[str, dict[str, Any]] = {}
    gps_with_race: list[str] = []
    for gp in gp_dirs:
        listing = gp_listings[gp]
        session_dirs = [
            item["name"] for item in listing.get("items", []) if item.get("contentType") == "directory"
        ]
        if "Race" in session_dirs:
            gps_with_race.append(gp)

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(list_directory_web, session, spec, commit_sha, f"{gp}/Race"): gp
            for gp in gps_with_race
        }
        for future in as_completed(futures):
            gp = futures[future]
            race_dir_listings[gp] = future.result()

    # Step 3: Optionally inspect every driver subdirectory inside every Race directory.
    driver_tasks: list[tuple[str, str]] = []
    race_driver_codes: dict[str, list[str]] = {}
    for gp in gps_with_race:
        race_items = race_dir_listings[gp].get("items", [])
        driver_codes = sorted(
            item["name"]
            for item in race_items
            if item.get("contentType") == "directory" and is_driver_dir(item["name"])
        )
        race_driver_codes[gp] = driver_codes
        if check_driver_dirs:
            for drv in driver_codes:
                driver_tasks.append((gp, drv))

    driver_results: dict[tuple[str, str], dict[str, Any]] = {}
    if check_driver_dirs and driver_tasks:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(inspect_driver_directory, session, spec, commit_sha, gp, drv): (gp, drv)
                for gp, drv in driver_tasks
            }
            for future in as_completed(futures):
                key = futures[future]
                driver_results[key] = future.result()

    # Step 4: Assemble structured race summaries and inventory rows in deterministic order.
    for gp in gp_dirs:
        gp_listing = gp_listings[gp]
        session_dirs = sorted(
            item["name"]
            for item in gp_listing.get("items", [])
            if item.get("contentType") == "directory"
        )
        excluded_present = [s for s in session_dirs if s in EXCLUDED_SESSIONS]

        if "Race" not in session_dirs:
            issue = "missing_race_directory" if gp_listing.get("ok") else f"gp_listing_error_{gp_listing.get('status')}"
            race_summaries.append(
                {
                    "race": gp,
                    "sessions": session_dirs,
                    "has_race": False,
                    "driver_count": 0,
                    "drivers_with_laptimes": 0,
                    "session_files": [],
                    "issues": [issue],
                }
            )
            inventory_rows.append(
                {
                    "season": spec.season,
                    "repository": spec.full_name,
                    "default_branch": meta["default_branch"],
                    "commit_sha": commit_sha,
                    "race": gp,
                    "session_type": "Race",
                    "driver": "",
                    "file_type": "session_directory",
                    "repository_path": f"{gp}/Race",
                    "raw_file_url": "",
                    "available": False,
                    "issues": issue,
                }
            )
            continue

        race_listing = race_dir_listings[gp]
        race_items = race_listing.get("items", [])
        race_files = sorted(
            item["name"] for item in race_items if item.get("contentType") == "file"
        )
        race_subdirs = sorted(
            item["name"] for item in race_items if item.get("contentType") == "directory"
        )
        driver_codes = race_driver_codes[gp]
        non_driver_subdirs = [d for d in race_subdirs if d not in driver_codes]

        race_issues: list[str] = []
        if not race_listing.get("ok"):
            race_issues.append(f"race_listing_error_{race_listing.get('status')}")
        if not driver_codes:
            race_issues.append("no_driver_directories")
        if non_driver_subdirs:
            race_issues.append(f"unexpected_subdirs:{'|'.join(non_driver_subdirs)}")

        known_names = {fname for fname, _ in CANDIDATE_SESSION_FILES}
        extra_files = [
            fname for fname in race_files if fname not in known_names and fname != "team_radio.json"
        ]
        if extra_files:
            race_issues.append(f"extra_session_files:{'|'.join(extra_files)}")

        # Record candidate session-level files.
        for filename, file_type in CANDIDATE_SESSION_FILES:
            available = filename in race_files
            repo_path = f"{gp}/Race/{filename}"
            file_issue = "" if available else "missing_file"
            inventory_rows.append(
                {
                    "season": spec.season,
                    "repository": spec.full_name,
                    "default_branch": meta["default_branch"],
                    "commit_sha": commit_sha,
                    "race": gp,
                    "session_type": "Race",
                    "driver": "",
                    "file_type": file_type,
                    "repository_path": repo_path,
                    "raw_file_url": build_raw_url(spec, commit_sha, repo_path) if available else "",
                    "available": available,
                    "issues": file_issue,
                }
            )

        # Record any unexpected non-radio JSON files discovered in Race/.
        for extra in extra_files:
            repo_path = f"{gp}/Race/{extra}"
            inventory_rows.append(
                {
                    "season": spec.season,
                    "repository": spec.full_name,
                    "default_branch": meta["default_branch"],
                    "commit_sha": commit_sha,
                    "race": gp,
                    "session_type": "Race",
                    "driver": "",
                    "file_type": f"other:{extra}",
                    "repository_path": repo_path,
                    "raw_file_url": build_raw_url(spec, commit_sha, repo_path),
                    "available": True,
                    "issues": "unlisted_session_file",
                }
            )

        # Record driver laptimes.json availability.
        drivers_with_laptimes = 0
        missing_laptimes_drivers: list[str] = []
        other_driver_files_found: list[str] = []

        for drv in driver_codes:
            repo_path = f"{gp}/Race/{drv}/laptimes.json"
            if check_driver_dirs:
                drv_res = driver_results[(gp, drv)]
                available = bool(drv_res["has_laptimes"])
                drv_issues: list[str] = []
                if not drv_res["ok"]:
                    drv_issues.append(f"driver_listing_error_{drv_res['status']}")
                elif not available:
                    drv_issues.append("missing_laptimes_json")
                    missing_laptimes_drivers.append(drv)
                else:
                    drivers_with_laptimes += 1
                if drv_res["other_non_tel_files"]:
                    tag = f"{drv}:{'+'.join(drv_res['other_non_tel_files'])}"
                    other_driver_files_found.append(tag)
                    drv_issues.append(f"other_files:{'+'.join(drv_res['other_non_tel_files'])}")
                issue_str = ";".join(drv_issues)
            else:
                available = False
                issue_str = "driver_dir_check_skipped"

            inventory_rows.append(
                {
                    "season": spec.season,
                    "repository": spec.full_name,
                    "default_branch": meta["default_branch"],
                    "commit_sha": commit_sha,
                    "race": gp,
                    "session_type": "Race",
                    "driver": drv,
                    "file_type": "driver_laptimes",
                    "repository_path": repo_path,
                    "raw_file_url": build_raw_url(spec, commit_sha, repo_path) if available else "",
                    "available": available,
                    "issues": issue_str,
                }
            )

        if missing_laptimes_drivers:
            race_issues.append(f"missing_driver_laptimes:{','.join(missing_laptimes_drivers)}")
        if other_driver_files_found:
            race_issues.append(f"other_driver_files:{','.join(other_driver_files_found)}")

        race_summaries.append(
            {
                "race": gp,
                "sessions": session_dirs,
                "excluded_sessions": excluded_present,
                "has_race": True,
                "driver_count": len(driver_codes),
                "drivers_with_laptimes": drivers_with_laptimes if check_driver_dirs else None,
                "session_files": race_files,
                "issues": race_issues,
            }
        )

    summary = {
        **meta,
        "top_level_files": sorted(top_files),
        "grand_prix_count": len(gp_dirs),
        "testing_dirs": testing_dirs,
        "other_top_dirs": other_dirs,
        "races_with_race_dir": sum(1 for r in race_summaries if r["has_race"]),
        "races": race_summaries,
    }
    return summary, inventory_rows


def _describe_value_type(value: Any) -> str:
    """Return a concise type label for schema inspection."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, list):
        return "list"
    if isinstance(value, dict):
        return "dict"
    return type(value).__name__


def summarize_json_payload(payload: Any) -> dict[str, Any]:
    """Summarize the top-level structure, field names, types, and null tokens of a JSON object."""
    if isinstance(payload, dict):
        keys = list(payload.keys())
        field_summary: dict[str, Any] = {}
        for key in keys:
            val = payload[key]
            if isinstance(val, list):
                elem_types = sorted({_describe_value_type(item) for item in val[:200]})
                none_str_count = sum(1 for item in val if item == "None")
                null_count = sum(1 for item in val if item is None)
                sample = next((item for item in val if item not in (None, "None")), val[0] if val else None)
                field_summary[key] = {
                    "container": "list",
                    "length": len(val),
                    "element_types": elem_types,
                    "null_count": null_count,
                    "none_string_count": none_str_count,
                    "sample": sample,
                }
            elif isinstance(val, dict):
                field_summary[key] = {
                    "container": "dict",
                    "subkeys": list(val.keys())[:20],
                }
            else:
                field_summary[key] = {
                    "container": _describe_value_type(val),
                    "sample": val,
                }
        return {"top_type": "dict", "key_count": len(keys), "fields": field_summary}

    if isinstance(payload, list):
        elem_types = sorted({_describe_value_type(item) for item in payload[:50]})
        first_dict_keys = list(payload[0].keys()) if payload and isinstance(payload[0], dict) else []
        return {
            "top_type": "list",
            "length": len(payload),
            "element_types": elem_types,
            "first_item_keys": first_dict_keys,
            "sample_first": payload[0] if payload else None,
        }

    return {"top_type": _describe_value_type(payload)}


def inspect_historical_schemas(
    session: requests.Session,
    repo_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Inspect representative historical JSON files for 2023, 2024, and 2025 ONLY.

    Strictly forbids inspecting data-bearing JSON files for any holdout season (2026).
    """
    results: dict[str, Any] = {}
    spec_by_season = {spec.season: spec for spec in REPOSITORIES}

    for repo_summary in repo_summaries:
        season = repo_summary["season"]
        if season in HOLDOUT_SEASONS:
            # Explicit guard: never read race payloads from the 2026 holdout season.
            results[season] = {"skipped": True, "reason": "holdout_season_2026_prohibited"}
            continue
        if season not in HISTORICAL_SEASONS:
            raise ValueError(f"Unsupported season for schema inspection: {season}")

        spec = spec_by_season[season]
        commit_sha = repo_summary["commit_sha"]
        races = [r for r in repo_summary.get("races", []) if r.get("has_race")]
        if not races:
            continue

        # Sample early, middle, and late races to catch mid-season schema changes.
        sample_indices = sorted({0, len(races) // 2, len(races) - 1})
        season_samples: dict[str, Any] = {}

        for idx in sample_indices:
            race_info = races[idx]
            race_name = race_info["race"]
            race_samples: dict[str, Any] = {}
            session_files = set(race_info.get("session_files", []))

            target_files = [
                "session_laptimes.json",
                "weather.json",
                "drivers.json",
                "session_info.json",
                "rcm.json",
                "overtakes.json",
            ]
            for fname in target_files:
                if fname not in session_files:
                    continue
                url = build_raw_url(spec, commit_sha, f"{race_name}/Race/{fname}")
                status, payload, _ = get_json_with_retry(session, url)
                if status == 200 and payload is not None:
                    race_samples[fname] = summarize_json_payload(payload)

            # Inspect one representative driver laptimes.json (prefer VER or first available).
            listing = list_directory_web(session, spec, commit_sha, f"{race_name}/Race")
            driver_dirs = sorted(
                item["name"]
                for item in listing.get("items", [])
                if item.get("contentType") == "directory" and is_driver_dir(item["name"])
            )
            sample_driver = "VER" if "VER" in driver_dirs else (driver_dirs[0] if driver_dirs else "")
            if sample_driver:
                drv_url = build_raw_url(spec, commit_sha, f"{race_name}/Race/{sample_driver}/laptimes.json")
                status, payload, _ = get_json_with_retry(session, drv_url)
                if status == 200 and payload is not None:
                    race_samples[f"{sample_driver}/laptimes.json"] = summarize_json_payload(payload)

            season_samples[race_name] = race_samples

        results[season] = season_samples

    return results


def write_inventory_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write the machine-readable repository inventory CSV."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "season",
        "repository",
        "default_branch",
        "commit_sha",
        "race",
        "session_type",
        "driver",
        "file_type",
        "repository_path",
        "raw_file_url",
        "available",
        "issues",
    ]
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the repository audit script."""
    parser = argparse.ArgumentParser(description="Audit TracingInsights F1 repositories for REBOUND Phase 01.")
    parser.add_argument(
        "--inventory-out",
        type=Path,
        default=Path("data/manifests/repository_inventory.csv"),
        help="Path for output repository inventory CSV.",
    )
    parser.add_argument(
        "--summary-out",
        type=Path,
        default=Path("data/manifests/repository_audit_summary.json"),
        help="Path for intermediate JSON audit summary.",
    )
    parser.add_argument(
        "--schema-out",
        type=Path,
        default=Path("data/manifests/historical_schema_summary.json"),
        help="Path for historical schema inspection JSON (2023-2025 only).",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=8,
        help="Maximum concurrent directory inspection requests.",
    )
    parser.add_argument(
        "--skip-driver-dirs",
        action="store_true",
        help="Skip per-driver directory listings (faster smoke test).",
    )
    parser.add_argument(
        "--inspect-schemas",
        action="store_true",
        help="Also inspect representative historical JSON schemas (2023-2025 only).",
    )
    return parser.parse_args()


def main() -> None:
    """Run the full Phase 01 repository inspection and save manifest outputs."""
    args = parse_args()
    session = create_http_session(pool_size=max(args.max_workers * 2, 16))

    all_summaries: list[dict[str, Any]] = []
    all_rows: list[dict[str, Any]] = []

    for spec in REPOSITORIES:
        print(f"Auditing {spec.full_name} (season {spec.season}, role={spec.role})...")
        summary, rows = audit_repository(
            session=session,
            spec=spec,
            max_workers=args.max_workers,
            check_driver_dirs=not args.skip_driver_dirs,
        )
        all_summaries.append(summary)
        all_rows.extend(rows)
        print(
            f"  -> GP dirs: {summary.get('grand_prix_count', 0)}, "
            f"Race dirs: {summary.get('races_with_race_dir', 0)}, "
            f"Inventory rows: {len(rows)}"
        )

    write_inventory_csv(all_rows, args.inventory_out)
    print(f"Wrote {len(all_rows)} inventory rows to {args.inventory_out}")

    args.summary_out.parent.mkdir(parents=True, exist_ok=True)
    args.summary_out.write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    print(f"Wrote audit summary to {args.summary_out}")

    if args.inspect_schemas:
        print("Inspecting representative historical schemas (2023-2025 only; 2026 strictly skipped)...")
        schema_summary = inspect_historical_schemas(session=session, repo_summaries=all_summaries)
        args.schema_out.parent.mkdir(parents=True, exist_ok=True)
        args.schema_out.write_text(json.dumps(schema_summary, indent=2), encoding="utf-8")
        print(f"Wrote historical schema summary to {args.schema_out}")


if __name__ == "__main__":
    main()
