import json

import numpy as np
import pandas as pd
import pytest

from src.data import loaders


@pytest.fixture
def loader_files(tmp_path, monkeypatch):
    processed = tmp_path / "processed"
    manifests = tmp_path / "manifests"
    processed.mkdir()
    manifests.mkdir()
    schema_path = tmp_path / "feature_schema.json"
    schema = {
        "columns": [
            {"name": "event_id", "dataset": "event", "group": "metadata"},
            {"name": "season", "dataset": "event", "group": "metadata"},
            {"name": "race_id", "dataset": "event", "group": "metadata"},
            {"name": "mandated_stint_limit_laps", "dataset": "event", "group": "metadata"},
            {"name": "pace_feature", "dataset": "event", "group": "feature"},
            {"name": "target_pace_delta", "dataset": "event", "group": "target"},
            {"name": "target_evaluable", "dataset": "event", "group": "target"},
            {"name": "lap_time_s", "dataset": "sequence", "group": "feature"},
            {"name": "tyre_age_laps", "dataset": "sequence_context", "group": "feature"},
            {"name": "y_delta", "dataset": "sequence", "group": "target"},
            {"name": "y_lap_time", "dataset": "sequence", "group": "target"},
            {"name": "future_lap_1", "dataset": "rollout", "group": "target"},
            {"name": "future_lap_2", "dataset": "rollout", "group": "target"},
            {"name": "target_pace_delta", "dataset": "rollout", "group": "target"},
        ],
        "sequence": {
            "step_features": ["lap_time_s"],
            "context_features": ["tyre_age_laps"],
        },
        "rollout": {
            "input_arrays": {
                "X_hist": ["N", 5, 1],
                "X_ctx_step1": ["N", 1],
                "X_ctx_step2": ["N", 1],
            },
            "target_arrays": {
                "future_lap_1": ["N"],
                "future_lap_2": ["N"],
                "target_pace_delta": ["N"],
            },
        },
    }
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    split_path = tmp_path / "split_manifest.json"
    split_path.write_text(
        json.dumps(
            {
                "experiments": {
                    "exp1_dev": {"train": {"2023": ["race_a"]}, "evaluate": {"2024": ["race_b"]}},
                    "exp2_backtest": {"train": {"2023": ["race_a"]}, "evaluate": {"2025": ["race_c"]}},
                    "exp3_final": {
                        "train": {"2023": ["race_a"], "2024": ["race_b"], "2025": ["race_c"]},
                        "evaluate": {"2026": {"race_ids": [], "sealed": True}},
                    },
                },
                "cv_2023_by_race": [
                    {
                        "fold": f"fold_{index}",
                        "train": {"2023": [f"race_{other}" for other in range(22) if other != index]},
                        "evaluate": {"2023": [f"race_{index}"]},
                    }
                    for index in range(22)
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(loaders, "PROCESSED_DIR", processed)
    monkeypatch.setattr(loaders, "MANIFEST_DIR", manifests)
    monkeypatch.setattr(loaders, "SCHEMA_PATH", schema_path)
    monkeypatch.setattr(loaders, "SPLIT_PATH", split_path)

    pd.DataFrame(
        {
            "event_id": ["e1", "e2", "e3"],
            "season": [2023, 2023, 2023],
            "race_id": ["race_a", "race_a", "race_b"],
            "mandated_stint_limit_laps": [np.nan, 18, np.nan],
            "pace_feature": [1.0, 2.0, 3.0],
            "target_pace_delta": [0.1, 0.2, 0.3],
            "target_evaluable": [True, True, True],
        }
    ).to_csv(processed / "rebound_features_2023.csv", index=False)
    for suffix, ids in (("", ["e1", "e2"]), ("_no_qatar", ["e1"])):
        pd.DataFrame(
            {"event_id": ids, "race_id": ["race_a"] * len(ids), "season": [2023] * len(ids)}
        ).to_csv(manifests / f"common_eval_events_2023{suffix}.csv", index=False)

    pd.DataFrame(
        [
            {"event_id": "e1", "season": 2023, "race_id": "race_a", "driver_id": "DRV",
             "array_index": 0, "included": True, "exclusion_reason": ""},
            {"event_id": "e3", "season": 2023, "race_id": "race_b", "driver_id": "DRV",
             "array_index": 1, "included": True, "exclusion_reason": ""},
            {"event_id": "e2", "season": 2023, "race_id": "race_a", "driver_id": "DRV",
             "array_index": np.nan, "included": False, "exclusion_reason": "test exclusion"},
        ]
    ).to_csv(processed / "rebound_rollout_index_2023.csv", index=False)
    np.savez_compressed(
        processed / "rebound_rollout_2023.npz",
        X_hist=np.zeros((2, 5, 1)),
        X_ctx_step1=np.zeros((2, 1)),
        X_ctx_step2=np.zeros((2, 1)),
        future_lap_1=np.zeros(2),
        future_lap_2=np.zeros(2),
        target_pace_delta=np.zeros(2),
        step_feature_names=np.asarray(["lap_time_s"]),
        ctx_feature_names=np.asarray(["tyre_age_laps"]),
    )
    pd.DataFrame(
        [{"sample_id": "s1", "season": 2023, "race_id": "race_a", "target_lap_number": 6}]
    ).to_csv(processed / "seq_windows_index_2023.csv", index=False)
    np.savez_compressed(
        processed / "seq_windows_2023.npz",
        X_seq=np.zeros((1, 5, 1)),
        X_ctx=np.zeros((1, 1)),
        y_delta=np.zeros(1),
        y_lap_time=np.zeros(1),
        step_feature_names=np.asarray(["lap_time_s"]),
        ctx_feature_names=np.asarray(["tyre_age_laps"]),
    )


@pytest.mark.parametrize(
    "loader,args",
    [
        (loaders.load_event_features, ("2026",)),
        (loaders.load_seq_windows, ("2026",)),
        (loaders.load_rollout, ("2026",)),
    ],
)
def test_loaders_refuse_sealed_2026_by_default(loader, args):
    with pytest.raises(PermissionError, match="2026 is sealed"):
        loader(*args)


def test_final_split_refuses_sealed_2026_by_default(loader_files):
    with pytest.raises(PermissionError, match="sealed 2026"):
        loaders.get_split("exp3_final")


def test_get_split_returns_race_held_out_cv_folds(loader_files):
    folds = loaders.get_split("cv_2023_by_race")["folds"]
    assert len(folds) == 22
    for fold in folds:
        assert not set(fold["train"]["2023"]).intersection(fold["evaluate"]["2023"])


def test_event_loader_excludes_targets_and_common_filter_is_exact(loader_files):
    X_all, _, _ = loaders.load_event_features("2023", common_only=False)
    X_common, y_common, meta_common = loaders.load_event_features("2023", common_only=True)
    _, _, meta_no_limit = loaders.load_event_features(
        "2023",
        common_only=True,
        exclude_mandated=True,
    )
    schema = json.loads(loaders.SCHEMA_PATH.read_text(encoding="utf-8"))
    targets = {column["name"] for column in schema["columns"] if column["group"] == "target"}
    expected_ids = set(
        pd.read_csv(loaders.MANIFEST_DIR / "common_eval_events_2023.csv")["event_id"].astype(str)
    )
    assert not targets.intersection(X_all.columns)
    assert not targets.intersection(X_common.columns)
    assert len(X_common) == len(y_common) == len(meta_common)
    assert set(meta_common["event_id"].astype(str)) == expected_ids
    assert set(meta_no_limit["event_id"].astype(str)) == {"e1"}
    assert set(X_common.columns) == {
        column["name"]
        for column in schema["columns"]
        if column["dataset"] == "event" and column["group"] == "feature"
    }


def test_rollout_common_filter_aligns_arrays_to_common_events(loader_files):
    arrays = loaders.load_rollout("2023", common_only=True)
    X_hist, X_ctx_1, X_ctx_2, future_1, future_2, target_delta, index = arrays
    expected_ids = set(
        pd.read_csv(loaders.MANIFEST_DIR / "common_eval_events_2023.csv")["event_id"].astype(str)
    )
    rollout_index = pd.read_csv(loaders.PROCESSED_DIR / "rebound_rollout_index_2023.csv")
    included_ids = set(
        rollout_index.loc[rollout_index["included"], "event_id"].astype(str)
    )
    assert set(index["event_id"].astype(str)) == expected_ids.intersection(included_ids)
    assert X_hist.shape[0] == X_ctx_1.shape[0] == X_ctx_2.shape[0] == len(index)
    assert future_1.shape == future_2.shape == target_delta.shape == (len(index),)


def test_sequence_loader_shapes_match_schema(loader_files):
    X_seq, X_ctx, y_delta, y_lap_time, index = loaders.load_seq_windows("2023")
    schema = json.loads(loaders.SCHEMA_PATH.read_text(encoding="utf-8"))
    assert X_seq.shape == (len(index), 5, len(schema["sequence"]["step_features"]))
    assert X_ctx.shape == (len(index), len(schema["sequence"]["context_features"]))
    assert y_delta.shape == y_lap_time.shape == (len(index),)
    assert pd.read_csv(loaders.PROCESSED_DIR / "seq_windows_index_2023.csv").shape[0] == len(index)


def test_2024_qatar_stays_in_no_mandated_manifest():
    flags = json.loads(
        (loaders.ROOT / "configs" / "race_flags.json").read_text(encoding="utf-8")
    )
    assert flags["races"]["2024_qatar_grand_prix"]["mandated_stint_limit_laps"] is None
    no_qatar = pd.read_csv(
        loaders.MANIFEST_DIR / "common_eval_events_2024_no_qatar.csv",
        usecols=["event_id", "race_id"],
    )
    qatar_events = no_qatar.loc[
        no_qatar["race_id"].astype(str).eq("2024_qatar_grand_prix")
    ]
    assert len(qatar_events) == 2


def test_2026_qatar_is_the_only_registered_2026_stint_limit():
    flags = json.loads(
        (loaders.ROOT / "configs" / "race_flags.json").read_text(encoding="utf-8")
    )
    qatar = {
        race_id: race_flag
        for race_id, race_flag in flags["races"].items()
        if race_id.startswith("2026_")
    }
    assert qatar == {
        "2026_qatar_grand_prix": {"mandated_stint_limit_laps": 27}
    }
