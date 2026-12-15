"""Build season/race split and common-evaluation manifests."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = ROOT / "data" / "processed"
MANIFEST_DIR = ROOT / "data" / "manifests"
SPLIT_PATH = ROOT / "configs" / "split_manifest.json"
DEVELOPMENT_SEASONS = ("2023", "2024", "2025")
SEASONS = (*DEVELOPMENT_SEASONS, "2026")


def _truth(value: object) -> bool:
    return str(value).strip().lower() in {"true", "1", "yes"}


def _race_ids(season: str) -> list[str]:
    path = PROCESSED_DIR / f"canonical_laps_{season}.csv"
    return sorted(pd.read_csv(path, usecols=["race_id"])["race_id"].dropna().astype(str).unique())


def build_split_manifest(authorize_holdout: bool = False) -> dict:
    races = {season: _race_ids(season) for season in DEVELOPMENT_SEASONS}
    if authorize_holdout:
        races["2026"] = _race_ids("2026")
    if len(races["2023"]) != 22:
        raise ValueError(f"Expected 22 2023 races for leave-one-race-out CV, got {len(races['2023'])}.")
    folds = []
    for held_out in races["2023"]:
        folds.append(
            {
                "fold": f"leave_out_{held_out}",
                "train": {"2023": [race for race in races["2023"] if race != held_out]},
                "evaluate": {"2023": [held_out]},
            }
        )
    manifest = {
        "schema_version": 1,
        "experiments": {
            "exp1_dev": {
                "train": {"2023": races["2023"]},
                "evaluate": {"2024": races["2024"]},
                "purpose": "model development and selection",
            },
            "exp2_backtest": {
                "train": {"2023": races["2023"], "2024": races["2024"]},
                "evaluate": {"2025": races["2025"]},
                "purpose": "historical backtest, run once per frozen model",
            },
            "exp3_final": {
                "train": {
                    "2023": races["2023"],
                    "2024": races["2024"],
                    "2025": races["2025"],
                },
                "evaluate": {
                    "2026": {
                        "race_ids": races.get("2026", []),
                        "sealed": not authorize_holdout,
                        "note": (
                            "Populated by the owner-run authorized 2026 manifest stage."
                            if authorize_holdout
                            else "Sealed: no 2026 race identifiers or data were loaded."
                        ),
                    }
                },
                "purpose": "single final evaluation after all model decisions are frozen",
            },
        },
        "cv_2023_by_race": folds,
        "rules": [
            "2024 results may be looked at many times during development.",
            "exp2_backtest is scored once per frozen model version. If anything changes after seeing 2025 results, the change must be logged and 2025 no longer counts as unseen for that version.",
            "exp3_final runs once. Nothing may be tuned on it.",
            "Folds are grouped by race; laps, events and sequence samples from one race never cross a fold boundary.",
            (
                "The owner-run authorized manifest stage populates the 2026 final split; agent access remains forbidden."
                if authorize_holdout
                else "The 2026 final split is represented as sealed and no 2026 race identifiers or data have been inspected."
            ),
        ],
    }
    SPLIT_PATH.parent.mkdir(parents=True, exist_ok=True)
    SPLIT_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def build_common_eval_manifests(
    seasons: Iterable[str] = DEVELOPMENT_SEASONS,
    authorize_holdout: bool = False,
) -> dict[str, int]:
    seasons = tuple(str(season) for season in seasons)
    if any(season not in SEASONS for season in seasons):
        raise ValueError(f"Unsupported manifest seasons: {seasons}")
    if "2026" in seasons and not authorize_holdout:
        raise ValueError("Season 2026 requires --authorize-holdout.")
    MANIFEST_DIR.mkdir(parents=True, exist_ok=True)
    counts: dict[str, int] = {}
    flags_path = ROOT / "configs" / "race_flags.json"
    flags = json.loads(flags_path.read_text(encoding="utf-8"))
    for season in seasons:
        event_path = PROCESSED_DIR / f"rebound_events_{season}.csv"
        rollout_path = PROCESSED_DIR / f"rebound_rollout_index_{season}.csv"
        events = pd.read_csv(event_path, usecols=["event_id", "race_id", "target_evaluable"])
        rollout = pd.read_csv(rollout_path, usecols=["event_id", "included"])
        evaluable_ids = set(
            events.loc[events["target_evaluable"].map(_truth), "event_id"].astype(str)
        )
        included_ids = set(
            rollout.loc[rollout["included"].map(_truth), "event_id"].astype(str)
        )
        common_ids = evaluable_ids & included_ids
        joined = events.loc[events["event_id"].astype(str).isin(common_ids), ["event_id", "race_id"]].copy()
        joined["season"] = int(season)
        joined = joined.sort_values(["race_id", "event_id"], kind="mergesort").reset_index(drop=True)
        joined.to_csv(MANIFEST_DIR / f"common_eval_events_{season}.csv", index=False)

        race_flags = flags.get("races", {})
        season_flags = {
            race_id: race_flag
            for race_id, race_flag in race_flags.items()
            if str(race_id).startswith(f"{season}_")
        }
        mandated_races = {
            str(race_id)
            for race_id, race_flag in season_flags.items()
            if race_flag.get("mandated_stint_limit_laps") is not None
        }
        without_mandated = joined.loc[
            ~joined["race_id"].astype(str).isin(mandated_races)
        ].copy()
        without_mandated.to_csv(
            MANIFEST_DIR / f"common_eval_events_{season}_no_qatar.csv",
            index=False,
        )
        counts[season] = len(joined)
        counts[f"{season}_no_qatar"] = len(without_mandated)
    return counts


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build REBOUND split and common-evaluation manifests.")
    parser.add_argument("--seasons", nargs="+", default=list(DEVELOPMENT_SEASONS), choices=SEASONS)
    parser.add_argument("--authorize-holdout", action="store_true")
    args = parser.parse_args(argv)
    if "2026" in args.seasons and not args.authorize_holdout:
        parser.error("2026 is sealed; pass --authorize-holdout.")
    build_split_manifest(authorize_holdout=args.authorize_holdout)
    counts = build_common_eval_manifests(
        args.seasons,
        authorize_holdout=args.authorize_holdout,
    )
    print("Common evaluation event counts (2025 is structural only):")
    for season in args.seasons:
        print(f"{season}: {counts[season]} total; {counts[f'{season}_no_qatar']} without mandated stint-limit races")


if __name__ == "__main__":
    main()
