# REBOUND — Phase 07: Feature Tables and Sequence Datasets

Save this file as `docs/prompts/phase_07.md`. Then paste into the VS Code agent:

> Execute Phase 07 exactly as written in docs/prompts/phase_07.md. Stop when it is complete.

---

## Goal

Build the model-ready inputs the student will use from Phase 09 onwards. Three datasets come out of this phase:

1. **Event feature table**: one row per pit-stop event, for the baselines, ridge regression and the MLP.
2. **Lap-level sequence windows**: thousands of "5 clean laps → next lap" samples to train the RNN/LSTM (decision D-001).
3. **Rebound rollout set**: one record per event, holding exactly what the sequence model is allowed to see at the end of the out-lap, so it can predict the two target laps itself.

This phase builds inputs only. It does not choose features, scale them, fit anything or report any target relationships.

## Scope

- 2023 and 2024: build everything and report counts plus missing-value rates.
- 2025: build with the same frozen code. Report row counts and missing-value rates only. Never report target values or distributions.
- 2026: do not open `data/holdout/`.
- No fitted scaling, imputation or encoding. Fixed encodings are allowed and must be documented: SOFT=0, MEDIUM=1, HARD=2 for the ordinal compound, and fixed one-hot columns for compound.
- Do not edit anything in `docs/prompts/`. Record amendments in `docs/PROGRESS.md`.

## The as-of rule

The prediction time is `prediction_session_time`, the end of the out-lap. Every event feature must be computable from laps whose `lap_end_time` is at or before that time, plus static facts known before the race. For the sequence windows, the cut-off is the end of the last history lap.

## Part A — event feature table

Output: `data/processed/rebound_features_<season>.csv`. Rows: the prediction-eligible events. Keep `target_evaluable` so the student can filter.

Column groups, in this order:

**Metadata (never model inputs):** `event_id`, `season`, `race_id`, `circuit_id`, `driver_id`, `team`, `transition` (e.g. "MEDIUM>HARD"), `mandated_stint_limit_laps`.

**Tyre features:**
- `old_compound_ord`, `new_compound_ord`, `compound_step` (= new − old)
- one-hot `old_is_soft/medium/hard`, `new_is_soft/medium/hard`
- `old_tyre_age`, `replacement_tyre_age`, `new_tyre_fresh`, `same_compound`

  Document in the schema that `tyre_age_laps` counts laps on the set *including laps from earlier sessions*, and starts at 1 on the out-lap of a fresh set. It is not "race laps on this stint".

**Old-stint features** (clean racing laps of the old stint before the pit-in lap only):
- `previous_lap_1/2/3`, `previous_mean_pace`, `previous_std`, `previous_slope` (lap 3 − lap 1)
- `old_stint_clean_laps`, `stint_best_clean_lap`, `stint_loss_s` (already in the event table, carry over)
- `old_stint_deg_slope_s_per_lap`: least-squares slope of lap time against `stint_lap_index`, over the old stint's clean laps. NaN if fewer than 5 clean laps.

**Pit and out-lap features** (both finished before the prediction time):
- `pit_lane_time_s` = pit-out session time − pit-in session time. Verify the semantics of `pit_in_time` and `pit_out_time` first, and document what the number includes.
- `out_lap_time_s`: the out-lap's own lap time, if present.
- `out_lap_vs_prev_mean_s` = `out_lap_time_s − previous_mean_pace`.
- `pit_window_yellow`

**Race context:**
- `pit_in_lap` (fuel-burn proxy)
- `position_at_outlap`, `gap_ahead_at_outlap_s`
- `race_ctx_n`, `race_ctx_median_delta` (carry over)
- `circuit_prior_n`, `circuit_prior_median_delta`: count and median `target_pace_delta` of evaluable events at the same `circuit_id` in the **previous season only**. 2023 rows get NaN, since there is no 2022 data. 2024 rows use 2023 events, and 2025 rows use 2024 events. Building this reads earlier-season targets as inputs, which is allowed. Do not print or report those target values anywhere.

**Weather at the prediction time** (as-of, from the out-lap row): `track_temp`, `air_temp`, `humidity`, plus `track_temp_change_5` = out-lap track temp − track temp at the lap 5 laps earlier. NaN if that lap is missing.

**Target block (last, kept separate):** `future_lap_1`, `future_lap_2`, `future_mean_pace`, `target_pace_delta`, `target_evaluable`.

Create `configs/race_flags.json` with `mandated_stint_limit_laps` per race. The student supplies these values; record their source as "student-supplied, from the race-weekend tyre regulations":
- `2023_qatar_grand_prix`: 18
- `2025_qatar_grand_prix`: 25

Every other race gets null. This is metadata for sensitivity checks, not a model input.

Do not create race-progress features (D-001 note: 2025 scheduled distances are unverified).

## Part B — lap-level sequence windows (for RNN/LSTM training)

Output: `data/processed/seq_windows_<season>.npz` plus `data/processed/seq_windows_index_<season>.csv`.

One sample = a history of K = 5 clean racing laps by one driver in one race, followed by a target lap that is also a clean racing lap.

**Consecutive rule.** The 6 laps (5 history + target) must be consecutive lap numbers, with one exception. The sequence may jump over exactly one pit stop, meaning exactly the pit-in lap and the out-lap are skipped, and only when that stop is a verified tyre replacement. Any other gap breaks the window. Allowing that one jump is what lets the model see old-tyre laps followed by new-tyre laps, which is the rebound situation.

**Per-step features** (each history lap), in this order:
`lap_time_s`, `sector_1_s`, `sector_2_s`, `sector_3_s`, `tyre_age_laps`, `stint_lap_index`, `compound_ord`, `is_soft`, `is_medium`, `is_hard`, `fresh_tyre`, `lap_number`, `track_temp_asof`, `gap_ahead_on_track_s`, `laps_since_prev_step` (1, or 3 across a pit jump; the first step gets 0)

**Target-lap context**, known before the target lap starts (the tyre on the car and the lap counter are known):
`tyre_age_laps`, `stint_lap_index`, `compound_ord`, `is_soft`, `is_medium`, `is_hard`, `fresh_tyre`, `lap_number`, `laps_since_prev_step`, `track_temp_asof_prev_lap` (the as-of value at the end of the last history lap, not the target lap's own)

**Targets:** `y_delta` = target lap time − last history lap time, and `y_lap_time` = the raw target lap time.

**Arrays in the npz:** `X_seq` (N, 5, 15), `X_ctx` (N, 10), `y_delta` (N,), `y_lap_time` (N,), `step_feature_names`, `ctx_feature_names`.

**Index CSV columns:** `sample_id`, `season`, `race_id`, `circuit_id`, `driver_id`, `target_lap_number`, `crosses_pit` (bool), `rebound_event_id` (the event whose future_lap_1 or future_lap_2 is this target lap, else empty), `rebound_step` (1, 2 or empty).

Report N per season, the share with `crosses_pit = True`, and how many samples have a non-empty `rebound_event_id`.

Note in the report that overlapping windows inside one race are expected for time-series data. This is why splits are made by season or race, never by sample.

## Part C — rebound rollout set (sequence model scored on events)

Output: `data/processed/rebound_rollout_<season>.npz` plus `rebound_rollout_index_<season>.csv`.

For each prediction-eligible event:

- `X_hist` (N, 5, 15): the 5 clean laps immediately before the pit-in lap (pit_in−5 … pit_in−1), using the same 15 per-step features as Part B. The event is included only if all 5 are clean racing laps of the old stint. Otherwise exclude it and record the reason.
- `X_ctx_step1` (N, 10): target-lap context for `future_lap_1` (lap pit_out+1), with `laps_since_prev_step` = 3.
- `X_ctx_step2` (N, 10): target-lap context for `future_lap_2` (lap pit_out+2), with `laps_since_prev_step` = 1.
- Targets: `future_lap_1`, `future_lap_2`, `target_pace_delta`, `target_evaluable`.

Explain this in the report in plain words. At the end of the out-lap, `future_lap_1` is unknown, so a model predicting `future_lap_2` must use its own prediction for lap 1, not the real one. This set gives no actual lap-1 time as an input for step 2. The student writes the rollout.

Report how many evaluable events survive the 5-clean-lap requirement, per season (2023 and 2024 only), compared with the event table count. Future model comparisons must use the common set of events that exist in both the event table and the rollout set.

## Part D — tests

`tests/test_features.py` must include:

1. **Future-perturbation test.** On a synthetic race, randomly change every lap whose `lap_end_time` is after an event's prediction time, then rebuild that event's features and rollout inputs. They must be identical. Do the same for one sequence window: change everything after the last history lap and assert `X_seq` and `X_ctx` are unchanged.
2. The window builder allows exactly one verified pit jump and breaks on any other gap. Include cases for an SC lap in the middle, a deleted lap, and two pit stops close together.
3. `previous_slope`, `stint_loss_s` and `old_stint_deg_slope_s_per_lap` match hand-computed values on a fixture.
4. `circuit_prior_*` for a 2024 row uses only 2023 events at the same circuit, and 2023 rows are NaN.
5. Every array's shape matches `configs/feature_schema.json`, and the feature-name lists in the npz match the schema order.
6. No target-block column appears in any feature list.
7. The builder refuses any 2026 path.

Run the full suite and report pass/fail/skip.

## Part E — schema and report

- `configs/feature_schema.json`: for every column, give its group (metadata, feature or target), unit, formula, source columns, the as-of evidence (which laps it reads) and availability per season.
- `reports/feature_engineering_report.md`:
  - rows per output per season
  - missing-value % per feature per season (2025 included; missingness is not outcome data)
  - the rollout coverage table
  - sequence window counts and the `crosses_pit` share
  - a short "how to load this" snippet showing `np.load` and the shapes
  - a list of features that are NaN for a whole season, and why (e.g. `circuit_prior_*` in 2023)

Update `docs/PROGRESS.md`. Do not commit. Stop after Phase 07.
