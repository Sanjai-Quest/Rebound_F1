"""Model-agnostic two-lap rollout for pit-stop rebound events."""

from __future__ import annotations

import numpy as np


STEP_NAMES = [
    "lap_time_s",
    "sector_1_s",
    "sector_2_s",
    "sector_3_s",
    "tyre_age_laps",
    "stint_lap_index",
    "compound_ord",
    "is_soft",
    "is_medium",
    "is_hard",
    "fresh_tyre",
    "lap_number",
    "track_temp_asof",
    "gap_ahead_on_track_s",
    "laps_since_prev_step",
]
CONTEXT_NAMES = [
    "tyre_age_laps",
    "stint_lap_index",
    "compound_ord",
    "is_soft",
    "is_medium",
    "is_hard",
    "fresh_tyre",
    "lap_number",
    "laps_since_prev_step",
    "track_temp_asof_prev_lap",
]


def rollout(
    model,
    preprocessor,
    X_hist,
    X_ctx_step1,
    X_ctx_step2,
    names,
    reference: str = "last",
) -> np.ndarray:
    X_hist = np.asarray(X_hist, dtype=float)
    X_ctx_step1 = np.asarray(X_ctx_step1, dtype=float)
    X_ctx_step2 = np.asarray(X_ctx_step2, dtype=float)
    names = dict(names)
    if names.get("step_names") != STEP_NAMES:
        raise ValueError("Context-name mismatch: step_names")
    if names.get("context_names") != CONTEXT_NAMES:
        raise ValueError("Context-name mismatch: context_names")

    model_name = model.__class__.__name__
    if model_name == "LapRidge":
        seq1, ctx1, seq_ind1, ctx_ind1 = preprocessor.transform(X_hist, X_ctx_step1)
        seq1 = np.concatenate([seq1, seq_ind1], axis=-1)
        ctx1 = np.concatenate([ctx1, ctx_ind1], axis=-1)
        delta1 = model.predict(seq1, ctx1)
    elif model_name == "L1GroupMedian":
        delta1 = model.predict(
            X_hist,
            X_ctx_step1,
            jump_position=np.full(len(X_hist), 5, dtype=int),
        )
    else:
        delta1 = model.predict(X_hist, X_ctx_step1)

    if reference not in {"last", "mean3"}:
        raise ValueError("reference must be 'last' or 'mean3'")
    if reference == "last":
        ref1 = X_hist[:, -1, 0].copy()
    else:
        ref1 = np.mean(X_hist[:, -3:, 0], axis=1)
    lap1 = ref1 + delta1

    synthetic = np.empty((len(X_hist), 15), dtype=float)
    synthetic[:, 0] = lap1
    last_sectors = X_hist[:, -1, 1:4]
    sector_total = np.nansum(last_sectors, axis=1)
    valid = sector_total > 0
    proportions = np.divide(
        np.nan_to_num(last_sectors),
        np.where(valid[:, None], sector_total[:, None], 1.0),
    )
    for index in range(3):
        synthetic[:, index + 1] = lap1 * proportions[:, index]

    synthetic[:, 4] = X_ctx_step1[:, 0]
    synthetic[:, 5] = X_ctx_step1[:, 1]
    synthetic[:, 6:11] = X_ctx_step1[:, 2:7]
    synthetic[:, 11] = X_ctx_step1[:, 7]
    synthetic[:, 12] = X_ctx_step1[:, 9]
    synthetic[:, 13] = X_hist[:, -1, 13]
    synthetic[:, 14] = X_ctx_step1[:, 8]

    synthetic_history = np.concatenate([X_hist[:, 1:, :], synthetic[:, None, :]], axis=1)
    if model_name == "LapRidge":
        seq2, ctx2, seq_ind2, ctx_ind2 = preprocessor.transform(
            synthetic_history,
            X_ctx_step2,
        )
        seq2 = np.concatenate([seq2, seq_ind2], axis=-1)
        ctx2 = np.concatenate([ctx2, ctx_ind2], axis=-1)
        delta2 = model.predict(seq2, ctx2)
    elif model_name == "L1GroupMedian":
        delta2 = model.predict(
            synthetic_history,
            X_ctx_step2,
            jump_position=np.full(len(synthetic_history), 5, dtype=int),
        )
    else:
        delta2 = model.predict(synthetic_history, X_ctx_step2)

    lap2 = lap1 + delta2
    if reference == "last":
        event_prediction = (lap1 + lap2) / 2.0 - np.mean(X_hist[:, :, 0], axis=1)
    else:
        ref2 = np.mean(synthetic_history[:, -3:, 0], axis=1)
        lap2 = ref2 + delta2
        event_prediction = (lap1 + lap2) / 2.0 - np.mean(X_hist[:, -3:, 0], axis=1)
    return event_prediction.astype(float)
