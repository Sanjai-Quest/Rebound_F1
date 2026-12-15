"""Tests for Phase 07 feature generation and temporal isolation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.data.build_features import (
    CONTEXT_FEATURE_NAMES,
    EVENT_COLUMNS,
    EVENT_FEATURE_COLUMNS,
    EVENT_METADATA_COLUMNS,
    EVENT_TARGET_COLUMNS,
    SEQUENCE_INDEX_COLUMNS,
    STEP_FEATURE_NAMES,
    build_circuit_priors,
    build_event_features,
    build_rollout_set,
    build_sequence_windows,
    feature_schema_document,
    validate_input_path,
)


def make_laps(
    lap_numbers: list[int],
    *,
    race_id: str = "2023_test_grand_prix",
    driver_id: str = "AAA",
    pit_pairs: tuple[tuple[int, int], ...] = (),
    unclean_laps: tuple[int, ...] = (),
    sc_laps: tuple[int, ...] = (),
    times: dict[int, float] | None = None,
) -> pd.DataFrame:
    pit_in_laps = {pin for pin, _ in pit_pairs}
    pit_out_laps = {pout for _, pout in pit_pairs}
    rows = []
    for lap in lap_numbers:
        before_stop = not pit_pairs or lap < pit_pairs[0][1]
        stint = 1 if before_stop else 2
        compound = "SOFT" if before_stop else "MEDIUM"
        row = {
            "season": 2023,
            "race_id": race_id,
            "race_name": "Test Grand Prix",
            "circuit_id": "test_circuit",
            "driver_id": driver_id,
            "team": "Test Team",
            "lap_number": lap,
            "lap_time_seconds": (times or {}).get(lap, 100.0 + lap),
            "sector_1_seconds": 30.0 + lap,
            "sector_2_seconds": 35.0 + lap,
            "sector_3_seconds": 35.0 + lap,
            "stint_number": stint,
            "tyre_compound": compound,
            "tyre_age_laps": lap if before_stop else lap - (pit_pairs[0][1] - 1),
            "fresh_tyre": not before_stop,
            "pit_in_time": (lap * 60.0 - 20.0) if lap in pit_in_laps else np.nan,
            "pit_out_time": (lap * 60.0 + 5.0) if lap in pit_out_laps else np.nan,
            "lap_start_time": lap * 60.0 - 50.0,
            "lap_end_time": lap * 60.0,
            "position": 5,
            "stint_lap_index": lap if before_stop else lap - (pit_pairs[0][1] - 1),
            "track_temp_asof": 30.0 + lap / 10.0,
            "air_temp_asof": 20.0 + lap / 10.0,
            "humidity_asof": 50.0,
            "gap_ahead_on_track_s": 1.5,
            "track_status_raw": "4" if lap in sc_laps else "1",
            "is_clean_racing_lap": (
                lap not in unclean_laps
                and lap not in sc_laps
                and lap not in (pit_in_laps | pit_out_laps)
            ),
            "clean_fail_reason": (
                "sc_vsc" if lap in sc_laps
                else "test" if lap in unclean_laps or lap in (pit_in_laps | pit_out_laps)
                else ""
            ),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def make_event(
    *,
    pin: int = 7,
    pout: int = 8,
    race_id: str = "2023_test_grand_prix",
    driver_id: str = "AAA",
    season: int = 2023,
) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "event_id": f"{season}_test_{driver_id}_pit_{pin}_{pout}",
                "season": season,
                "race_id": race_id,
                "race_name": "Test Grand Prix",
                "driver_id": driver_id,
                "team": "Test Team",
                "old_stint_number": 1,
                "new_stint_number": 2,
                "pit_in_lap": pin,
                "pit_out_lap": pout,
                "prediction_session_time": pout * 60.0,
                "old_compound": "SOFT",
                "new_compound": "MEDIUM",
                "old_tyre_age": pin,
                "replacement_tyre_age": 1,
                "same_compound": False,
                "new_tyre_fresh": True,
                "previous_lap_1": 101.0,
                "previous_lap_2": 103.0,
                "previous_lap_3": 105.0,
                "previous_mean_pace": 103.0,
                "gap_ahead_at_outlap_s": 1.5,
                "stint_best_clean_lap": 99.0,
                "stint_loss_s": 4.0,
                "old_stint_clean_laps": pin - 1,
                "race_ctx_n": 0,
                "race_ctx_median_delta": np.nan,
                "pit_window_yellow": False,
                "future_lap_1": 109.0,
                "future_lap_2": 110.0,
                "future_mean_pace": 109.5,
                "target_pace_delta": 6.5,
                "prediction_eligible": True,
                "target_evaluable": True,
            }
        ]
    )


def test_future_perturbation_does_not_change_event_or_rollout_inputs() -> None:
    laps = make_laps(list(range(1, 21)), pit_pairs=((7, 8),))
    events = make_event()
    flags = {"2023_test_grand_prix": {"mandated_stint_limit_laps": None}}
    before_features = build_event_features(events, laps, "2023", flags)
    before_rollout, _ = build_rollout_set(events, laps, "2023")

    perturbed = laps.copy()
    future = perturbed["lap_end_time"] > events.iloc[0]["prediction_session_time"]
    rng = np.random.default_rng(2027)
    future_count = int(future.sum())
    for column in (
        "lap_time_seconds",
        "sector_1_seconds",
        "sector_2_seconds",
        "sector_3_seconds",
        "tyre_age_laps",
        "stint_lap_index",
        "tyre_compound",
        "fresh_tyre",
        "track_temp_asof",
        "air_temp_asof",
        "humidity_asof",
        "gap_ahead_on_track_s",
        "position",
    ):
        if column == "tyre_compound":
            perturbed.loc[future, column] = rng.choice(["SOFT", "MEDIUM", "HARD"], future_count)
        elif column == "fresh_tyre":
            perturbed.loc[future, column] = rng.choice([True, False], future_count)
        elif column in {"tyre_age_laps", "stint_lap_index", "position"}:
            perturbed.loc[future, column] = rng.integers(1, 50, future_count)
        else:
            perturbed.loc[future, column] = rng.normal(500.0, 10.0, future_count)
    after_features = build_event_features(events, perturbed, "2023", flags)
    after_rollout, _ = build_rollout_set(events, perturbed, "2023")

    pd.testing.assert_frame_equal(
        before_features[list(EVENT_METADATA_COLUMNS + EVENT_FEATURE_COLUMNS)],
        after_features[list(EVENT_METADATA_COLUMNS + EVENT_FEATURE_COLUMNS)],
    )
    for name in ("X_hist", "X_ctx_step1", "X_ctx_step2"):
        np.testing.assert_array_equal(before_rollout[name], after_rollout[name])


def test_future_perturbation_does_not_change_sequence_inputs() -> None:
    laps = make_laps(list(range(1, 21)), pit_pairs=((7, 8),))
    events = make_event()
    before_arrays, before_index = build_sequence_windows(laps, events, "2023")
    sample_index = before_index.index[before_index["target_lap_number"].eq(15)][0]
    target_row = before_index.loc[sample_index]
    cutoff_lap = int(target_row["target_lap_number"]) - 1

    perturbed = laps.copy()
    future = perturbed["lap_number"] > cutoff_lap
    rng = np.random.default_rng(2041)
    future_count = int(future.sum())
    for column in (
        "lap_time_seconds",
        "sector_1_seconds",
        "sector_2_seconds",
        "sector_3_seconds",
        "tyre_age_laps",
        "stint_lap_index",
        "tyre_compound",
        "fresh_tyre",
        "track_temp_asof",
        "air_temp_asof",
        "humidity_asof",
        "gap_ahead_on_track_s",
        "position",
    ):
        if column == "tyre_compound":
            perturbed.loc[future, column] = rng.choice(["SOFT", "MEDIUM", "HARD"], future_count)
        elif column == "fresh_tyre":
            perturbed.loc[future, column] = rng.choice([True, False], future_count)
        elif column in {"tyre_age_laps", "stint_lap_index", "position"}:
            perturbed.loc[future, column] = rng.integers(1, 50, future_count)
        else:
            perturbed.loc[future, column] = rng.normal(500.0, 10.0, future_count)
    after_arrays, after_index = build_sequence_windows(perturbed, events, "2023")
    after_sample = after_index.index[after_index["target_lap_number"].eq(15)][0]

    np.testing.assert_array_equal(before_arrays["X_seq"][sample_index], after_arrays["X_seq"][after_sample])
    np.testing.assert_array_equal(before_arrays["X_ctx"][sample_index], after_arrays["X_ctx"][after_sample])


def test_sequence_window_allows_one_verified_pit_jump_inside_history() -> None:
    laps = make_laps(
        [1, 2, 3, 4, 5, 6, 7, 8],
        pit_pairs=((4, 5),),
        unclean_laps=(4, 5),
    )
    events = make_event(pin=4, pout=5)
    arrays, index = build_sequence_windows(laps, events, "2023")
    match = index.loc[index["target_lap_number"].eq(8)]

    assert len(match) == 1
    sample = int(match.index[0])
    assert bool(match.iloc[0]["crosses_pit"])
    assert arrays["X_seq"][sample, :, 14].tolist() == [0.0, 1.0, 1.0, 3.0, 1.0]
    assert arrays["X_seq"].shape[1:] == (5, 15)


def test_target_boundary_pit_jump_context_survives_future_perturbation() -> None:
    laps = make_laps(list(range(1, 16)), pit_pairs=((8, 9),))
    events = make_event(pin=8, pout=9)
    before_arrays, before_index = build_sequence_windows(laps, events, "2023")
    match = before_index.loc[before_index["target_lap_number"].eq(10)]
    assert len(match) == 1
    sample_index = int(match.index[0])
    assert match.iloc[0]["jump_position"] == 5
    assert bool(match.iloc[0]["crosses_pit"])
    assert match.iloc[0]["rebound_event_id"] == events.iloc[0]["event_id"]
    assert int(match.iloc[0]["rebound_step"]) == 1
    assert before_arrays["X_ctx"][sample_index, 2] == 1.0
    assert before_arrays["X_ctx"][sample_index, 8] == 3.0

    perturbed = laps.copy()
    rng = np.random.default_rng(907)
    after_outlap = perturbed["lap_end_time"] > 9 * 60.0
    future_count = int(after_outlap.sum())
    for column in (
        "lap_time_seconds",
        "sector_1_seconds",
        "sector_2_seconds",
        "sector_3_seconds",
        "tyre_age_laps",
        "stint_lap_index",
        "tyre_compound",
        "fresh_tyre",
        "track_temp_asof",
        "air_temp_asof",
        "humidity_asof",
        "gap_ahead_on_track_s",
        "position",
    ):
        if column == "tyre_compound":
            perturbed.loc[after_outlap, column] = rng.choice(
                ["SOFT", "MEDIUM", "HARD"], future_count
            )
        elif column == "fresh_tyre":
            perturbed.loc[after_outlap, column] = rng.choice(
                [True, False], future_count
            )
        elif column in {"tyre_age_laps", "stint_lap_index", "position"}:
            perturbed.loc[after_outlap, column] = rng.integers(1, 50, future_count)
        else:
            perturbed.loc[after_outlap, column] = rng.normal(500.0, 10.0, future_count)
    perturbed.loc[perturbed["lap_number"].eq(9), "lap_time_seconds"] = -1000.0
    after_arrays, after_index = build_sequence_windows(perturbed, events, "2023")
    after_sample = int(after_index.index[after_index["target_lap_number"].eq(10)][0])

    np.testing.assert_array_equal(
        before_arrays["X_seq"][sample_index], after_arrays["X_seq"][after_sample]
    )
    np.testing.assert_array_equal(
        before_arrays["X_ctx"][sample_index], after_arrays["X_ctx"][after_sample]
    )


@pytest.mark.parametrize(
    ("lap_numbers", "unclean", "sc_laps", "pit_pairs"),
    [
        ([1, 2, 3, 4, 5, 6], (), (3,), ()),  # SC lap breaks the run.
        ([1, 2, 4, 5, 6, 7], (), (), ()),  # Deleted lap creates an unsupported gap.
        ([1, 2, 5, 6, 9, 10], (), (), ((3, 4), (7, 8))),  # Two stops in one window.
    ],
    ids=["sc-lap", "deleted-lap", "two-stops"],
)
def test_sequence_window_rejects_unsupported_or_multiple_gaps(
    lap_numbers: list[int],
    unclean: tuple[int, ...],
    sc_laps: tuple[int, ...],
    pit_pairs: tuple[tuple[int, int], ...],
) -> None:
    laps = make_laps(lap_numbers, unclean_laps=unclean, sc_laps=sc_laps, pit_pairs=pit_pairs)
    events = pd.concat(
        [make_event(pin=pin, pout=pout) for pin, pout in pit_pairs],
        ignore_index=True,
    ) if pit_pairs else make_event(pin=30, pout=31)
    _, index = build_sequence_windows(laps, events, "2023")
    assert index.empty


def test_event_slopes_and_stint_loss_match_hand_calculation() -> None:
    times = {lap: 90.0 + (lap * 2.0) for lap in range(1, 13)}
    laps = make_laps(list(range(1, 13)), pit_pairs=((7, 8),), times=times)
    event = make_event(pin=7, pout=8)
    result = build_event_features(
        event,
        laps,
        "2023",
        {"2023_test_grand_prix": {"mandated_stint_limit_laps": None}},
    ).iloc[0]

    assert result["previous_slope"] == pytest.approx(4.0)
    assert result["previous_std"] == pytest.approx(2.0)
    assert result["stint_loss_s"] == pytest.approx(4.0)
    assert result["old_stint_deg_slope_s_per_lap"] == pytest.approx(2.0)
    assert result["pit_lane_time_s"] == pytest.approx(85.0)
    assert result["out_lap_vs_prev_mean_s"] == pytest.approx(3.0)

    rollout, _ = build_rollout_set(event, laps, "2023")
    assert rollout["X_ctx_step1"][0, 0] == pytest.approx(2.0)
    assert rollout["X_ctx_step2"][0, 0] == pytest.approx(3.0)
    assert rollout["X_ctx_step1"][0, 8] == 3.0
    assert rollout["X_ctx_step2"][0, 8] == 1.0


def test_circuit_prior_uses_only_previous_season_events() -> None:
    prior_laps = pd.DataFrame(
        [
            {"race_id": "2023_a", "circuit_id": "circuit_a"},
            {"race_id": "2023_b", "circuit_id": "circuit_b"},
        ]
    )
    prior_events = pd.DataFrame(
        [
            {"race_id": "2023_a", "target_evaluable": True, "target_pace_delta": 1.0},
            {"race_id": "2023_a", "target_evaluable": True, "target_pace_delta": 3.0},
            {"race_id": "2023_a", "target_evaluable": False, "target_pace_delta": 900.0},
            {"race_id": "2023_b", "target_evaluable": True, "target_pace_delta": 50.0},
        ]
    )
    priors = build_circuit_priors("2024", prior_events, prior_laps)
    assert priors["circuit_a"] == (2, 2.0)
    assert priors["circuit_b"] == (1, 50.0)
    assert build_circuit_priors("2023", prior_events, prior_laps) == {}
    blocked_priors = build_circuit_priors(
        "2024",
        prior_events,
        prior_laps,
        {"2023_a": {"mandated_stint_limit_laps": 18}},
    )
    assert pd.isna(blocked_priors["circuit_a"][0])
    assert pd.isna(blocked_priors["circuit_a"][1])
    assert blocked_priors["circuit_b"] == (1, 50.0)

    laps_2023 = make_laps(list(range(1, 13)), pit_pairs=((7, 8),))
    event_2023 = make_event()
    unavailable = build_event_features(
        event_2023,
        laps_2023,
        "2023",
        {},
        {"test_circuit": (2, 2.0)},
    ).iloc[0]
    assert pd.isna(unavailable["circuit_prior_n"])
    assert pd.isna(unavailable["circuit_prior_median_delta"])

    laps_2024 = make_laps(
        list(range(1, 13)),
        race_id="2024_test_grand_prix",
        pit_pairs=((7, 8),),
    )
    laps_2024["circuit_id"] = "circuit_a"
    event_2024 = make_event(season=2024, race_id="2024_test_grand_prix")
    available = build_event_features(
        event_2024,
        laps_2024,
        "2024",
        {},
        priors,
    ).iloc[0]
    assert available["circuit_prior_n"] == 2
    assert available["circuit_prior_median_delta"] == pytest.approx(2.0)

    limited_event = build_event_features(
        event_2024,
        laps_2024,
        "2024",
        {"2024_test_grand_prix": {"mandated_stint_limit_laps": 25}},
        priors,
    ).iloc[0]
    assert pd.isna(limited_event["circuit_prior_n"])
    assert pd.isna(limited_event["circuit_prior_median_delta"])


def test_npz_shapes_and_feature_names_match_schema_without_targets_in_inputs() -> None:
    schema = feature_schema_document()
    assert schema["event_columns"] == list(EVENT_COLUMNS)
    assert schema["sequence"]["step_features"] == list(STEP_FEATURE_NAMES)
    assert schema["sequence"]["context_features"] == list(CONTEXT_FEATURE_NAMES)
    assert schema["sequence"]["array_shapes"]["X_seq"] == ["N", 5, 15]
    assert schema["sequence"]["array_shapes"]["X_ctx"] == ["N", 10]
    assert not set(EVENT_TARGET_COLUMNS).intersection(schema["sequence"]["step_features"])
    assert not set(EVENT_TARGET_COLUMNS).intersection(schema["sequence"]["context_features"])
    assert all(column in EVENT_COLUMNS for column in EVENT_METADATA_COLUMNS)
    assert list(SEQUENCE_INDEX_COLUMNS) == schema["sequence"]["index_columns"]

    laps = make_laps(list(range(1, 21)), pit_pairs=((7, 8),))
    arrays, _ = build_sequence_windows(laps, make_event(), "2023")
    rollout_arrays, _ = build_rollout_set(make_event(), laps, "2023")
    assert arrays["X_seq"].shape[1:] == tuple(schema["sequence"]["array_shapes"]["X_seq"][1:])
    assert arrays["X_ctx"].shape[1:] == tuple(schema["sequence"]["array_shapes"]["X_ctx"][1:])
    assert arrays["step_feature_names"].tolist() == schema["sequence"]["step_features"]
    assert arrays["ctx_feature_names"].tolist() == schema["sequence"]["context_features"]
    for name, shape in schema["rollout"]["input_arrays"].items():
        assert rollout_arrays[name].shape[1:] == tuple(shape[1:])
    for name, shape in schema["rollout"]["target_arrays"].items():
        assert rollout_arrays[name].shape[1:] == tuple(shape[1:])
    assert rollout_arrays["step_feature_names"].tolist() == schema["sequence"]["step_features"]
    assert rollout_arrays["ctx_feature_names"].tolist() == schema["sequence"]["context_features"]


def test_builder_requires_authorization_for_2026_processed_paths() -> None:
    with pytest.raises(ValueError, match="raw holdout paths"):
        validate_input_path("data/holdout/2026/example.csv")
    with pytest.raises(ValueError, match="Season 2026 requires"):
        validate_input_path("data/processed/canonical_laps_2026.csv")
    authorized_path = validate_input_path(
        "data/processed/canonical_laps_2026.csv",
        authorize_holdout=True,
    )
    assert authorized_path.name == "canonical_laps_2026.csv"
    with pytest.raises(ValueError, match="raw holdout paths"):
        validate_input_path(
            "data/holdout/2026/example.csv",
            authorize_holdout=True,
        )
