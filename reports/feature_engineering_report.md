# REBOUND Phase 07 — Feature Engineering

This phase builds feature inputs and structural datasets only; it does not fit, score, or compare models. 2025 target outcomes are present only where required by the output schemas and are not summarized here. The 2026 holdout was not opened.

## Output row counts

| Season | Event features | Sequence windows | Rollout included | Rollout index events |
|---:|---:|---:|---:|---:|
| 2023 | 433 | 13818 | 384 | 433 |
| 2024 | 495 | 16176 | 468 | 495 |
| 2025 | 425 | 15826 | 399 | 425 |

## Sequence coverage

| Season | Samples | Cross-pit share | Jump 0 | Jump 1 | Jump 2 | Jump 3 | Jump 4 | Jump 5 | Rebound step 1 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2023 | 13818 | 0.1327 | 11985 | 352 | 367 | 377 | 370 | 367 | 367 |
| 2024 | 16176 | 0.1369 | 13961 | 425 | 432 | 448 | 454 | 456 | 456 |
| 2025 | 15826 | 0.1193 | 13938 | 360 | 372 | 383 | 389 | 384 | 384 |

Overlapping windows within a race are expected for time-series data. Splits must be by season or race, never by sample.

A pit jump at position 5 ends the history immediately before pit-in; the target context is populated from the verified out-lap, available at the start of the target lap. This supplies the first clean post-stop lap case while keeping all history features before the pit stop.

## Rollout coverage (2023–2024)

| Season | Eligible event rows | Target-evaluable events | Rollout included | Target-evaluable and included |
|---:|---:|---:|---:|---:|
| 2023 | 433 | 391 | 384 | 349 |
| 2024 | 495 | 467 | 468 | 441 |

At the end of the out-lap, the first future lap has not happened. The step-2 rollout context therefore contains no observed first-lap time; the student must feed the model's own first-lap prediction into the rollout.

## Input missing-value rates (%)

Rates exclude target columns. The 2025 section reports feature missingness only; no 2025 target values or distributions are summarized.

### 2023

| Dataset / feature | Missing (%) |
|---|---:|
| event.old_compound_ord | 0.0000 |
| event.new_compound_ord | 0.0000 |
| event.compound_step | 0.0000 |
| event.old_is_soft | 0.0000 |
| event.old_is_medium | 0.0000 |
| event.old_is_hard | 0.0000 |
| event.new_is_soft | 0.0000 |
| event.new_is_medium | 0.0000 |
| event.new_is_hard | 0.0000 |
| event.old_tyre_age | 0.0000 |
| event.replacement_tyre_age | 0.0000 |
| event.new_tyre_fresh | 0.0000 |
| event.same_compound | 0.0000 |
| event.previous_lap_1 | 0.0000 |
| event.previous_lap_2 | 0.0000 |
| event.previous_lap_3 | 0.0000 |
| event.previous_mean_pace | 0.0000 |
| event.previous_std | 0.0000 |
| event.previous_slope | 0.0000 |
| event.old_stint_clean_laps | 0.0000 |
| event.stint_best_clean_lap | 0.0000 |
| event.stint_loss_s | 0.0000 |
| event.old_stint_deg_slope_s_per_lap | 3.6952 |
| event.pit_lane_time_s | 0.0000 |
| event.out_lap_time_s | 0.0000 |
| event.out_lap_vs_prev_mean_s | 0.0000 |
| event.pit_window_yellow | 0.0000 |
| event.pit_in_lap | 0.0000 |
| event.position_at_outlap | 0.0000 |
| event.gap_ahead_at_outlap_s | 0.0000 |
| event.race_ctx_n | 0.0000 |
| event.race_ctx_median_delta | 12.0092 |
| event.circuit_prior_n | 100.0000 |
| event.circuit_prior_median_delta | 100.0000 |
| event.track_temp | 0.0000 |
| event.air_temp | 0.0000 |
| event.humidity | 0.0000 |
| event.track_temp_change_5 | 0.0000 |
| sequence_step.lap_time_s | 0.0000 |
| sequence_step.sector_1_s | 0.0000 |
| sequence_step.sector_2_s | 0.0000 |
| sequence_step.sector_3_s | 0.0000 |
| sequence_step.tyre_age_laps | 0.0000 |
| sequence_step.stint_lap_index | 0.0000 |
| sequence_step.compound_ord | 0.0000 |
| sequence_step.is_soft | 0.0000 |
| sequence_step.is_medium | 0.0000 |
| sequence_step.is_hard | 0.0000 |
| sequence_step.fresh_tyre | 0.0000 |
| sequence_step.lap_number | 0.0000 |
| sequence_step.track_temp_asof | 0.0000 |
| sequence_step.gap_ahead_on_track_s | 0.0000 |
| sequence_step.laps_since_prev_step | 0.0000 |
| sequence_context.tyre_age_laps | 0.0000 |
| sequence_context.stint_lap_index | 0.0000 |
| sequence_context.compound_ord | 0.0000 |
| sequence_context.is_soft | 0.0000 |
| sequence_context.is_medium | 0.0000 |
| sequence_context.is_hard | 0.0000 |
| sequence_context.fresh_tyre | 0.0000 |
| sequence_context.lap_number | 0.0000 |
| sequence_context.laps_since_prev_step | 0.0000 |
| sequence_context.track_temp_asof_prev_lap | 0.0000 |
| rollout_step.lap_time_s | 0.0000 |
| rollout_step.sector_1_s | 0.0000 |
| rollout_step.sector_2_s | 0.0000 |
| rollout_step.sector_3_s | 0.0000 |
| rollout_step.tyre_age_laps | 0.0000 |
| rollout_step.stint_lap_index | 0.0000 |
| rollout_step.compound_ord | 0.0000 |
| rollout_step.is_soft | 0.0000 |
| rollout_step.is_medium | 0.0000 |
| rollout_step.is_hard | 0.0000 |
| rollout_step.fresh_tyre | 0.0000 |
| rollout_step.lap_number | 0.0000 |
| rollout_step.track_temp_asof | 0.0000 |
| rollout_step.gap_ahead_on_track_s | 0.0000 |
| rollout_step.laps_since_prev_step | 0.0000 |
| rollout_context.tyre_age_laps_step1 | 0.0000 |
| rollout_context.stint_lap_index_step1 | 0.0000 |
| rollout_context.compound_ord_step1 | 0.0000 |
| rollout_context.is_soft_step1 | 0.0000 |
| rollout_context.is_medium_step1 | 0.0000 |
| rollout_context.is_hard_step1 | 0.0000 |
| rollout_context.fresh_tyre_step1 | 0.0000 |
| rollout_context.lap_number_step1 | 0.0000 |
| rollout_context.laps_since_prev_step_step1 | 0.0000 |
| rollout_context.track_temp_asof_prev_lap_step1 | 0.0000 |
| rollout_context.tyre_age_laps_step2 | 0.0000 |
| rollout_context.stint_lap_index_step2 | 0.0000 |
| rollout_context.compound_ord_step2 | 0.0000 |
| rollout_context.is_soft_step2 | 0.0000 |
| rollout_context.is_medium_step2 | 0.0000 |
| rollout_context.is_hard_step2 | 0.0000 |
| rollout_context.fresh_tyre_step2 | 0.0000 |
| rollout_context.lap_number_step2 | 0.0000 |
| rollout_context.laps_since_prev_step_step2 | 0.0000 |
| rollout_context.track_temp_asof_prev_lap_step2 | 0.0000 |

### 2024

| Dataset / feature | Missing (%) |
|---|---:|
| event.old_compound_ord | 0.0000 |
| event.new_compound_ord | 0.0000 |
| event.compound_step | 0.0000 |
| event.old_is_soft | 0.0000 |
| event.old_is_medium | 0.0000 |
| event.old_is_hard | 0.0000 |
| event.new_is_soft | 0.0000 |
| event.new_is_medium | 0.0000 |
| event.new_is_hard | 0.0000 |
| event.old_tyre_age | 0.0000 |
| event.replacement_tyre_age | 0.0000 |
| event.new_tyre_fresh | 0.0000 |
| event.same_compound | 0.0000 |
| event.previous_lap_1 | 0.0000 |
| event.previous_lap_2 | 0.0000 |
| event.previous_lap_3 | 0.0000 |
| event.previous_mean_pace | 0.0000 |
| event.previous_std | 0.0000 |
| event.previous_slope | 0.0000 |
| event.old_stint_clean_laps | 0.0000 |
| event.stint_best_clean_lap | 0.0000 |
| event.stint_loss_s | 0.0000 |
| event.old_stint_deg_slope_s_per_lap | 2.6263 |
| event.pit_lane_time_s | 0.0000 |
| event.out_lap_time_s | 0.0000 |
| event.out_lap_vs_prev_mean_s | 0.0000 |
| event.pit_window_yellow | 0.0000 |
| event.pit_in_lap | 0.0000 |
| event.position_at_outlap | 0.0000 |
| event.gap_ahead_at_outlap_s | 0.0000 |
| event.race_ctx_n | 0.0000 |
| event.race_ctx_median_delta | 16.1616 |
| event.circuit_prior_n | 0.0000 |
| event.circuit_prior_median_delta | 13.5354 |
| event.track_temp | 0.0000 |
| event.air_temp | 0.0000 |
| event.humidity | 0.0000 |
| event.track_temp_change_5 | 0.0000 |
| sequence_step.lap_time_s | 0.0000 |
| sequence_step.sector_1_s | 0.0000 |
| sequence_step.sector_2_s | 0.0000 |
| sequence_step.sector_3_s | 0.0000 |
| sequence_step.tyre_age_laps | 0.0000 |
| sequence_step.stint_lap_index | 0.0000 |
| sequence_step.compound_ord | 0.0000 |
| sequence_step.is_soft | 0.0000 |
| sequence_step.is_medium | 0.0000 |
| sequence_step.is_hard | 0.0000 |
| sequence_step.fresh_tyre | 0.0000 |
| sequence_step.lap_number | 0.0000 |
| sequence_step.track_temp_asof | 0.0000 |
| sequence_step.gap_ahead_on_track_s | 0.0000 |
| sequence_step.laps_since_prev_step | 0.0000 |
| sequence_context.tyre_age_laps | 0.0000 |
| sequence_context.stint_lap_index | 0.0000 |
| sequence_context.compound_ord | 0.0000 |
| sequence_context.is_soft | 0.0000 |
| sequence_context.is_medium | 0.0000 |
| sequence_context.is_hard | 0.0000 |
| sequence_context.fresh_tyre | 0.0000 |
| sequence_context.lap_number | 0.0000 |
| sequence_context.laps_since_prev_step | 0.0000 |
| sequence_context.track_temp_asof_prev_lap | 0.0000 |
| rollout_step.lap_time_s | 0.0000 |
| rollout_step.sector_1_s | 0.0000 |
| rollout_step.sector_2_s | 0.0000 |
| rollout_step.sector_3_s | 0.0000 |
| rollout_step.tyre_age_laps | 0.0000 |
| rollout_step.stint_lap_index | 0.0000 |
| rollout_step.compound_ord | 0.0000 |
| rollout_step.is_soft | 0.0000 |
| rollout_step.is_medium | 0.0000 |
| rollout_step.is_hard | 0.0000 |
| rollout_step.fresh_tyre | 0.0000 |
| rollout_step.lap_number | 0.0000 |
| rollout_step.track_temp_asof | 0.0000 |
| rollout_step.gap_ahead_on_track_s | 0.0000 |
| rollout_step.laps_since_prev_step | 0.0000 |
| rollout_context.tyre_age_laps_step1 | 0.0000 |
| rollout_context.stint_lap_index_step1 | 0.0000 |
| rollout_context.compound_ord_step1 | 0.0000 |
| rollout_context.is_soft_step1 | 0.0000 |
| rollout_context.is_medium_step1 | 0.0000 |
| rollout_context.is_hard_step1 | 0.0000 |
| rollout_context.fresh_tyre_step1 | 0.0000 |
| rollout_context.lap_number_step1 | 0.0000 |
| rollout_context.laps_since_prev_step_step1 | 0.0000 |
| rollout_context.track_temp_asof_prev_lap_step1 | 0.0000 |
| rollout_context.tyre_age_laps_step2 | 0.0000 |
| rollout_context.stint_lap_index_step2 | 0.0000 |
| rollout_context.compound_ord_step2 | 0.0000 |
| rollout_context.is_soft_step2 | 0.0000 |
| rollout_context.is_medium_step2 | 0.0000 |
| rollout_context.is_hard_step2 | 0.0000 |
| rollout_context.fresh_tyre_step2 | 0.0000 |
| rollout_context.lap_number_step2 | 0.0000 |
| rollout_context.laps_since_prev_step_step2 | 0.0000 |
| rollout_context.track_temp_asof_prev_lap_step2 | 0.0000 |

### 2025

| Dataset / feature | Missing (%) |
|---|---:|
| event.old_compound_ord | 0.0000 |
| event.new_compound_ord | 0.0000 |
| event.compound_step | 0.0000 |
| event.old_is_soft | 0.0000 |
| event.old_is_medium | 0.0000 |
| event.old_is_hard | 0.0000 |
| event.new_is_soft | 0.0000 |
| event.new_is_medium | 0.0000 |
| event.new_is_hard | 0.0000 |
| event.old_tyre_age | 0.0000 |
| event.replacement_tyre_age | 0.0000 |
| event.new_tyre_fresh | 0.0000 |
| event.same_compound | 0.0000 |
| event.previous_lap_1 | 0.0000 |
| event.previous_lap_2 | 0.0000 |
| event.previous_lap_3 | 0.0000 |
| event.previous_mean_pace | 0.0000 |
| event.previous_std | 0.0000 |
| event.previous_slope | 0.0000 |
| event.old_stint_clean_laps | 0.0000 |
| event.stint_best_clean_lap | 0.0000 |
| event.stint_loss_s | 0.0000 |
| event.old_stint_deg_slope_s_per_lap | 1.1765 |
| event.pit_lane_time_s | 0.0000 |
| event.out_lap_time_s | 0.0000 |
| event.out_lap_vs_prev_mean_s | 0.0000 |
| event.pit_window_yellow | 0.0000 |
| event.pit_in_lap | 0.0000 |
| event.position_at_outlap | 0.0000 |
| event.gap_ahead_at_outlap_s | 0.0000 |
| event.race_ctx_n | 0.0000 |
| event.race_ctx_median_delta | 13.1765 |
| event.circuit_prior_n | 0.0000 |
| event.circuit_prior_median_delta | 13.6471 |
| event.track_temp | 0.0000 |
| event.air_temp | 0.0000 |
| event.humidity | 0.0000 |
| event.track_temp_change_5 | 0.0000 |
| sequence_step.lap_time_s | 0.0000 |
| sequence_step.sector_1_s | 0.0000 |
| sequence_step.sector_2_s | 0.0000 |
| sequence_step.sector_3_s | 0.0000 |
| sequence_step.tyre_age_laps | 0.0758 |
| sequence_step.stint_lap_index | 0.0000 |
| sequence_step.compound_ord | 0.0000 |
| sequence_step.is_soft | 0.0000 |
| sequence_step.is_medium | 0.0000 |
| sequence_step.is_hard | 0.0000 |
| sequence_step.fresh_tyre | 0.0000 |
| sequence_step.lap_number | 0.0000 |
| sequence_step.track_temp_asof | 0.0000 |
| sequence_step.gap_ahead_on_track_s | 0.0000 |
| sequence_step.laps_since_prev_step | 0.0000 |
| sequence_context.tyre_age_laps | 0.0758 |
| sequence_context.stint_lap_index | 0.0000 |
| sequence_context.compound_ord | 0.0000 |
| sequence_context.is_soft | 0.0000 |
| sequence_context.is_medium | 0.0000 |
| sequence_context.is_hard | 0.0000 |
| sequence_context.fresh_tyre | 0.0000 |
| sequence_context.lap_number | 0.0000 |
| sequence_context.laps_since_prev_step | 0.0000 |
| sequence_context.track_temp_asof_prev_lap | 0.0000 |
| rollout_step.lap_time_s | 0.0000 |
| rollout_step.sector_1_s | 0.0000 |
| rollout_step.sector_2_s | 0.0000 |
| rollout_step.sector_3_s | 0.0000 |
| rollout_step.tyre_age_laps | 0.0000 |
| rollout_step.stint_lap_index | 0.0000 |
| rollout_step.compound_ord | 0.0000 |
| rollout_step.is_soft | 0.0000 |
| rollout_step.is_medium | 0.0000 |
| rollout_step.is_hard | 0.0000 |
| rollout_step.fresh_tyre | 0.0000 |
| rollout_step.lap_number | 0.0000 |
| rollout_step.track_temp_asof | 0.0000 |
| rollout_step.gap_ahead_on_track_s | 0.0000 |
| rollout_step.laps_since_prev_step | 0.0000 |
| rollout_context.tyre_age_laps_step1 | 0.0000 |
| rollout_context.stint_lap_index_step1 | 0.0000 |
| rollout_context.compound_ord_step1 | 0.0000 |
| rollout_context.is_soft_step1 | 0.0000 |
| rollout_context.is_medium_step1 | 0.0000 |
| rollout_context.is_hard_step1 | 0.0000 |
| rollout_context.fresh_tyre_step1 | 0.0000 |
| rollout_context.lap_number_step1 | 0.0000 |
| rollout_context.laps_since_prev_step_step1 | 0.0000 |
| rollout_context.track_temp_asof_prev_lap_step1 | 0.0000 |
| rollout_context.tyre_age_laps_step2 | 0.0000 |
| rollout_context.stint_lap_index_step2 | 0.0000 |
| rollout_context.compound_ord_step2 | 0.0000 |
| rollout_context.is_soft_step2 | 0.0000 |
| rollout_context.is_medium_step2 | 0.0000 |
| rollout_context.is_hard_step2 | 0.0000 |
| rollout_context.fresh_tyre_step2 | 0.0000 |
| rollout_context.lap_number_step2 | 0.0000 |
| rollout_context.laps_since_prev_step_step2 | 0.0000 |
| rollout_context.track_temp_asof_prev_lap_step2 | 0.0000 |

## Features missing for a whole season

- `event.circuit_prior_n` in 2023; `event.circuit_prior_median_delta` in 2023

`circuit_prior_n` and `circuit_prior_median_delta` are wholly unavailable in 2023 because the previous-season (2022) event table is outside the project data.

## How to load the arrays

```python
import numpy as np

with np.load('data/processed/seq_windows_2023.npz', allow_pickle=False) as data:
    X_seq = data['X_seq']  # (N, 5, 15)
    X_ctx = data['X_ctx']  # (N, 10)
    y_delta = data['y_delta']  # (N,)
```

## Feature and timing definitions

The feature schema documents formulas, units, source columns, availability and as-of evidence for every event and sequence input. `pit_in_time` and `pit_out_time` are session-relative pit-lane entry and exit markers; their difference spans pit-lane transit and stationary service. Tyre age counts laps on the set including earlier sessions and starts at 1 on the out-lap of a fresh set.

History inputs use only laps through the fifth history lap. For a position-5 pit jump, target context comes from the verified out-lap, which has ended by target-lap start; no value from the target lap itself is used.

## Race flags

`mandated_stint_limit_laps` is metadata for sensitivity checks, not a model input. The supplied regulations set 2023 Qatar to 18 laps and 2025 Qatar to 25 laps; all other races are null.
