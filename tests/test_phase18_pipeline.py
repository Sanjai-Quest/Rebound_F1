from __future__ import annotations

import builtins
import os
import sys
from datetime import datetime
from pathlib import Path

import pytest

import run_pipeline
import src.validation.audit as audit
from src.validation.manifests import build_common_eval_manifests


def _holdout_audit_sandbox(monkeypatch, tmp_path: Path) -> Path:
    source = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "data"
        / "normalize.py"
    ).read_text(encoding="utf-8")
    normalize_path = tmp_path / "src" / "data" / "normalize.py"
    normalize_path.parent.mkdir(parents=True)
    normalize_path.write_text(source, encoding="utf-8")
    manifests = tmp_path / "data" / "manifests"
    manifests.mkdir(parents=True)
    monkeypatch.setattr(audit, "ROOT", tmp_path)
    monkeypatch.setattr(audit, "MANIFESTS", manifests)
    monkeypatch.setattr(
        audit,
        "_prereg_2026_commit_timestamp",
        lambda: datetime.fromisoformat("2026-12-15T12:00:00+00:00"),
    )
    return manifests / "holdout_access_log.csv"


def _reject_holdout_path(path: object) -> None:
    try:
        value = os.fspath(path)
    except TypeError:
        return
    normalized = str(value).replace("\\", "/").lower()
    if "/data/holdout/" in normalized or normalized.endswith("/data/holdout"):
        raise AssertionError(f"Development pipeline attempted holdout I/O: {value}")


def test_2026_pipeline_requires_authorization_before_stage_io() -> None:
    with pytest.raises(ValueError, match="requires --authorize-holdout"):
        run_pipeline.run_pipeline(["normalize"], ["2026"])
    with pytest.raises(ValueError, match="requires --authorize-holdout"):
        build_common_eval_manifests(["2026"])


def test_authorized_submodule_command_carries_holdout_flag(monkeypatch, tmp_path: Path) -> None:
    captured: list[list[str]] = []

    def fake_run(command: list[str], cwd: Path, check: bool) -> None:
        captured.append(command)

    monkeypatch.setattr(run_pipeline, "ROOT", tmp_path)
    monkeypatch.setattr(run_pipeline.subprocess, "run", fake_run)

    run_pipeline._run_module("src.data.normalize", ["2026"], authorize_holdout=True)

    assert captured == [[
        sys.executable,
        "-m",
        "src.data.normalize",
        "--seasons",
        "2026",
        "--authorize-holdout",
    ]]


def test_development_pipeline_does_not_read_holdout(monkeypatch) -> None:
    original_open = builtins.open
    original_path_open = Path.open
    original_exists = Path.exists
    original_is_file = Path.is_file
    original_iterdir = Path.iterdir
    forwarded: list[tuple[str, tuple[str, ...], bool]] = []

    def guarded_open(file, *args, **kwargs):
        _reject_holdout_path(file)
        return original_open(file, *args, **kwargs)

    def guarded_path_open(self, *args, **kwargs):
        _reject_holdout_path(self)
        return original_path_open(self, *args, **kwargs)

    def guarded_exists(self):
        _reject_holdout_path(self)
        return original_exists(self)

    def guarded_is_file(self):
        _reject_holdout_path(self)
        return original_is_file(self)

    def guarded_iterdir(self):
        _reject_holdout_path(self)
        return original_iterdir(self)

    def record_module(module: str, seasons: list[str] | None = None, authorize_holdout: bool = False):
        forwarded.append((module, tuple(seasons or ()), authorize_holdout))

    monkeypatch.setattr(builtins, "open", guarded_open)
    monkeypatch.setattr(Path, "open", guarded_path_open)
    monkeypatch.setattr(Path, "exists", guarded_exists)
    monkeypatch.setattr(Path, "is_file", guarded_is_file)
    monkeypatch.setattr(Path, "iterdir", guarded_iterdir)
    monkeypatch.setattr(run_pipeline, "_run_module", record_module)
    monkeypatch.setattr(run_pipeline, "_write_stage_times", lambda *_args: None)

    run_pipeline.run_pipeline(
        ["download", "normalize", "clean", "extract", "features"],
        ["2023", "2024", "2025"],
    )

    assert forwarded
    assert all(seasons == ("2023", "2024", "2025") for _, seasons, _ in forwarded)
    assert all(not authorized for _, _, authorized in forwarded)


def test_holdout_audit_allows_only_the_explicitly_guarded_normalizer(
    monkeypatch,
    tmp_path: Path,
) -> None:
    _holdout_audit_sandbox(monkeypatch, tmp_path)
    source = (
        Path(__file__).resolve().parents[1] / "src" / "data" / "normalize.py"
    ).read_text(encoding="utf-8")
    normalize_path = tmp_path / "src" / "data" / "normalize.py"

    passed, detail = audit._audit_holdout_guards()
    assert passed, detail

    normalize_path.write_text(
        source.replace(
            "season in HOLDOUT_SEASONS and not authorize_holdout",
            "season in HOLDOUT_SEASONS and True",
        ),
        encoding="utf-8",
    )
    passed, detail = audit._audit_holdout_guards()
    assert not passed
    assert "src\\data\\normalize.py" in detail


def test_holdout_audit_lists_authorized_access_after_preregistration(
    monkeypatch,
    tmp_path: Path,
) -> None:
    access_log = _holdout_audit_sandbox(monkeypatch, tmp_path)
    access_log.write_text(
        "timestamp_utc,seasons,stages,authorization\n"
        "2026-12-15T12:01:00+00:00,2026,\"normalize,clean,extract,features\",--authorize-holdout\n",
        encoding="utf-8",
    )

    passed, detail = audit._audit_holdout_guards()

    assert passed, detail
    assert "Logged holdout access is authorized and after prereg-2026" in detail
    assert "Holdout access log: 1 entry" in detail
    assert "2026-12-15T12:01:00+00:00" in detail
    assert (
        "python run_pipeline.py --stages normalize clean extract features "
        "--seasons 2026 --authorize-holdout"
    ) in detail


@pytest.mark.parametrize(
    ("timestamp", "seasons", "authorization", "reason"),
    [
        (
            "2026-12-15T12:01:00+00:00",
            "2026",
            "",
            "missing --authorize-holdout",
        ),
        (
            "2026-12-15T12:00:00+00:00",
            "2026",
            "--authorize-holdout",
            "timestamp is not after prereg-2026",
        ),
        (
            "2026-12-15T12:01:00+00:00",
            "2025",
            "--authorize-holdout",
            "does not identify season 2026",
        ),
    ],
)
def test_holdout_audit_rejects_unauthorized_or_pre_registration_entries(
    monkeypatch,
    tmp_path: Path,
    timestamp: str,
    seasons: str,
    authorization: str,
    reason: str,
) -> None:
    access_log = _holdout_audit_sandbox(monkeypatch, tmp_path)
    access_log.write_text(
        "timestamp_utc,seasons,stages,authorization\n"
        f"{timestamp},{seasons},normalize,{authorization}\n",
        encoding="utf-8",
    )

    passed, detail = audit._audit_holdout_guards()

    assert not passed
    assert reason in detail
