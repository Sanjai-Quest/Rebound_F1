"""Automated unit tests for REBOUND Phase 02 selective downloader."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import MagicMock

import pytest
import requests

from src.data.download import (
    DownloadTask,
    build_download_plan,
    compute_sha256,
    execute_task,
    merge_manifest_rows,
    validate_json_bytes,
)


def _sample_config(tmp_path: Path) -> dict:
    return {
        "inventory_csv": str(tmp_path / "inventory.csv"),
        "manifest_csv": str(tmp_path / "manifest.csv"),
        "failed_log": str(tmp_path / "failed.log"),
        "raw_dir": str(tmp_path / "raw"),
        "holdout_dir": str(tmp_path / "holdout"),
        "development_seasons": ["2023", "2024", "2025"],
        "holdout_seasons": ["2026"],
        "lap_strategy": "prefer_session_else_driver",
        "session_file_types": ["weather", "drivers", "rcm", "session_info"],
        "request": {
            "timeout_seconds": 5,
            "max_retries": 2,
            "backoff_base_seconds": 0.01,
            "max_backoff_seconds": 0.05,
            "max_workers": 2,
        },
        "validation": {
            "min_file_size_bytes": {
                "session_laptimes": 10,
                "driver_laptimes": 10,
                "weather": 10,
                "drivers": 10,
                "rcm": 10,
                "session_info": 10,
            }
        },
    }


def _valid_laptimes_bytes(season: str = "2023", drv: str = "VER") -> bytes:
    payload = {
        "lap": [1, 2],
        "time": [92.1, 91.5],
        "compound": ["MEDIUM", "MEDIUM"],
        "stint": [1, 1],
        "life": [1, 2],
        "fresh": [True, True],
        "pin": ["None", "None"],
        "pout": ["None", "None"],
        "status": ["1", "1"],
        "drv": [drv, drv],
        "sesT": [3800.0, 3891.5],
        "lST": [3707.9, 3800.0],
        "lSD": [f"{season}-03-05T15:03:00.000", f"{season}-03-05T15:04:32.000"],
        "iacc": [False, True],
        "del": [False, False],
        "ff1G": [False, False],
    }
    return json.dumps(payload).encode("utf-8")


def test_build_download_plan_prefers_session_over_driver_and_routes_holdout(tmp_path: Path) -> None:
    cfg = _sample_config(tmp_path)
    inventory = [
        # 2023 Bahrain has session_laptimes=True -> driver_laptimes should be omitted
        {
            "season": "2023",
            "repository": "TracingInsights/2023",
            "default_branch": "main",
            "commit_sha": "abc",
            "race": "Bahrain Grand Prix",
            "session_type": "Race",
            "driver": "",
            "file_type": "session_laptimes",
            "repository_path": "Bahrain Grand Prix/Race/session_laptimes.json",
            "raw_file_url": "https://example.com/2023/sl.json",
            "available": "True",
            "issues": "",
        },
        {
            "season": "2023",
            "repository": "TracingInsights/2023",
            "default_branch": "main",
            "commit_sha": "abc",
            "race": "Bahrain Grand Prix",
            "session_type": "Race",
            "driver": "VER",
            "file_type": "driver_laptimes",
            "repository_path": "Bahrain Grand Prix/Race/VER/laptimes.json",
            "raw_file_url": "https://example.com/2023/VER.json",
            "available": "True",
            "issues": "",
        },
        {
            "season": "2023",
            "repository": "TracingInsights/2023",
            "default_branch": "main",
            "commit_sha": "abc",
            "race": "Bahrain Grand Prix",
            "session_type": "Race",
            "driver": "",
            "file_type": "corners",
            "repository_path": "Bahrain Grand Prix/Race/corners.json",
            "raw_file_url": "https://example.com/2023/corners.json",
            "available": "True",
            "issues": "",
        },
        # 2025 Bahrain has session_laptimes=False -> driver_laptimes must be included
        {
            "season": "2025",
            "repository": "TracingInsights-Archive/2025",
            "default_branch": "main",
            "commit_sha": "def",
            "race": "Bahrain Grand Prix",
            "session_type": "Race",
            "driver": "",
            "file_type": "session_laptimes",
            "repository_path": "Bahrain Grand Prix/Race/session_laptimes.json",
            "raw_file_url": "",
            "available": "False",
            "issues": "missing_file",
        },
        {
            "season": "2025",
            "repository": "TracingInsights-Archive/2025",
            "default_branch": "main",
            "commit_sha": "def",
            "race": "Bahrain Grand Prix",
            "session_type": "Race",
            "driver": "VER",
            "file_type": "driver_laptimes",
            "repository_path": "Bahrain Grand Prix/Race/VER/laptimes.json",
            "raw_file_url": "https://example.com/2025/VER.json",
            "available": "True",
            "issues": "",
        },
        # 2026 holdout routing
        {
            "season": "2026",
            "repository": "TracingInsights/2026",
            "default_branch": "main",
            "commit_sha": "ghi",
            "race": "Australian Grand Prix",
            "session_type": "Race",
            "driver": "",
            "file_type": "weather",
            "repository_path": "Australian Grand Prix/Race/weather.json",
            "raw_file_url": "https://example.com/2026/weather.json",
            "available": "True",
            "issues": "",
        },
    ]

    tasks = build_download_plan(inventory, cfg, seasons=["2023", "2025", "2026"])
    pairs = [(t.season, t.file_type, t.driver, t.is_holdout) for t in tasks]

    assert ("2023", "session_laptimes", "", False) in pairs
    assert ("2023", "driver_laptimes", "VER", False) not in pairs
    assert ("2023", "corners", "", False) not in pairs
    assert ("2025", "driver_laptimes", "VER", False) in pairs
    assert ("2026", "weather", "", True) in pairs

    holdout_task = next(t for t in tasks if t.season == "2026")
    assert "holdout" in holdout_task.local_path.parts
    dev_task = next(t for t in tasks if t.season == "2023")
    assert "raw" in dev_task.local_path.parts


def test_validate_json_bytes_checks_structure_and_ownership(tmp_path: Path) -> None:
    min_map = {"session_laptimes": 10, "driver_laptimes": 10, "session_info": 10, "drivers": 10}
    task = DownloadTask(
        season="2023",
        race="Bahrain Grand Prix",
        session_type="Race",
        driver="VER",
        file_type="driver_laptimes",
        repository="TracingInsights/2023",
        source_url="https://example.com/VER/laptimes.json",
        commit_sha="abc",
        repository_path="Bahrain Grand Prix/Race/VER/laptimes.json",
        local_path=tmp_path / "laptimes.json",
        available=True,
        is_holdout=False,
    )

    ok, err = validate_json_bytes(_valid_laptimes_bytes("2023", "VER"), task, min_map)
    assert ok and err == ""

    bad_season_ok, bad_season_err = validate_json_bytes(_valid_laptimes_bytes("2024", "VER"), task, min_map)
    assert not bad_season_ok and "season_mismatch" in bad_season_err

    bad_drv_ok, bad_drv_err = validate_json_bytes(_valid_laptimes_bytes("2023", "HAM"), task, min_map)
    assert not bad_drv_ok and "driver_mismatch" in bad_drv_err

    corrupt_ok, corrupt_err = validate_json_bytes(b"{not-json-at-all", task, min_map)
    assert not corrupt_ok and "invalid_json" in corrupt_err


def test_execute_task_atomic_write_resume_and_retry(tmp_path: Path) -> None:
    cfg = _sample_config(tmp_path)
    raw_bytes = _valid_laptimes_bytes("2023", "VER")
    dest = tmp_path / "raw" / "2023" / "Bahrain Grand Prix" / "Race" / "session_laptimes.json"

    task = DownloadTask(
        season="2023",
        race="Bahrain Grand Prix",
        session_type="Race",
        driver="",
        file_type="session_laptimes",
        repository="TracingInsights/2023",
        source_url="https://example.com/sl.json",
        commit_sha="abc",
        repository_path="Bahrain Grand Prix/Race/session_laptimes.json",
        local_path=dest,
        available=True,
        is_holdout=False,
    )

    # First response 503, second response 200.
    resp_fail = MagicMock(status_code=503, headers={})
    resp_ok = MagicMock(status_code=200, content=raw_bytes, headers={})
    session = MagicMock()
    session.get.side_effect = [resp_fail, resp_ok]

    res1 = execute_task(session, task, existing_entry=None, config=cfg)
    assert res1["download_status"] == "downloaded"
    assert res1["retry_count"] == "1"
    assert res1["sha256"] == compute_sha256(raw_bytes)
    assert dest.read_bytes() == raw_bytes

    # Second run should skip without calling session.get again.
    session.get.reset_mock()
    res2 = execute_task(session, task, existing_entry=res1, config=cfg)
    assert res2["download_status"] == "skipped_validated"
    session.get.assert_not_called()

    # Corrupting local file triggers re-download.
    dest.write_bytes(b'{"corrupt": true}')
    session.get.side_effect = [resp_ok]
    res3 = execute_task(session, task, existing_entry=res1, config=cfg)
    assert res3["download_status"] == "downloaded"
    assert dest.read_bytes() == raw_bytes


def test_execute_task_failure_leaves_no_partial_file(tmp_path: Path) -> None:
    cfg = _sample_config(tmp_path)
    dest = tmp_path / "raw" / "2023" / "Bahrain Grand Prix" / "Race" / "weather.json"
    task = DownloadTask(
        season="2023",
        race="Bahrain Grand Prix",
        session_type="Race",
        driver="",
        file_type="weather",
        repository="TracingInsights/2023",
        source_url="https://example.com/weather.json",
        commit_sha="abc",
        repository_path="Bahrain Grand Prix/Race/weather.json",
        local_path=dest,
        available=True,
        is_holdout=False,
    )

    session = MagicMock()
    session.get.side_effect = requests.Timeout("timed out")

    res = execute_task(session, task, existing_entry=None, config=cfg)
    assert res["download_status"] == "failed"
    assert res["retry_count"] == "2"
    assert "Timeout" in res["error_message"]
    assert not dest.exists()


def test_merge_manifest_rows_updates_existing_key() -> None:
    existing = {
        "2023|Bahrain Grand Prix|weather|data/raw/2023/Bahrain Grand Prix/Race/weather.json": {
            "season": "2023",
            "race": "Bahrain Grand Prix",
            "file_type": "weather",
            "local_path": "data/raw/2023/Bahrain Grand Prix/Race/weather.json",
            "download_status": "failed",
        }
    }
    new_rows = [
        {
            "season": "2023",
            "race": "Bahrain Grand Prix",
            "file_type": "weather",
            "local_path": "data/raw/2023/Bahrain Grand Prix/Race/weather.json",
            "download_status": "downloaded",
        }
    ]
    merged = merge_manifest_rows(existing, new_rows)
    assert len(merged) == 1
    assert merged[0]["download_status"] == "downloaded"
