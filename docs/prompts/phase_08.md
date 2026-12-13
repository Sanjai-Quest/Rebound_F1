# REBOUND — Phase 08: Splits, Leakage Audit and Reproducible Pipeline

Save this file as `docs/prompts/phase_08.md`. After Phase 07.1 is committed, paste into the VS Code agent:

> Execute Phase 08 exactly as written in docs/prompts/phase_08.md. Stop when it is complete.

---

## Goal

This is the last phase the agent owns. After it, the student writes every model. The job here is to lock down the data so that any score the student reports later can be trusted:

- every split is defined in a file, not in someone's head
- the evaluation set is the same for every model
- leakage checks run automatically
- the whole pipeline rebuilds from one command
- 2026 stays sealed until the student deliberately opens it

## Scope

- Same rules as before: no models, no baselines, no target statistics for 2025, nothing read from `data/holdout/`.
- Do not edit `docs/prompts/`. Record amendments in `docs/PROGRESS.md`.

## Part A — split manifests

Create `configs/split_manifest.json` with these experiments. List every race by `race_id` and every split by season.

| Experiment | Train | Evaluate | Purpose |
|---|---|---|---|
| `exp1_dev` | 2023 | 2024 | model development and selection |
| `exp2_backtest` | 2023 + 2024 | 2025 | historical backtest, run once per frozen model |
| `exp3_final` | 2023 + 2024 + 2025 | 2026 | final evaluation, run once, after everything is frozen |

Also add `cv_2023_by_race`: leave-one-race-out folds inside 2023 (one fold per race, 22 folds). The student uses these for tuning inside the training season. Folds are by race, never by event or sample.

Add a field `rules` to the manifest that states, in plain sentences:
- 2024 results may be looked at many times during development.
- `exp2_backtest` is scored once per frozen model version. If anything changes after seeing 2025 results, the change must be logged and 2025 no longer counts as unseen for that version.
- `exp3_final` runs once. Nothing may be tuned on it.

## Part B — common evaluation sets

All models must be compared on exactly the same events, otherwise the comparison means nothing.

For 2023 and 2024, build `data/manifests/common_eval_events_<season>.csv`: event_ids that are `target_evaluable` AND present in the rollout set (`included = True`). For 2025, build the same file structurally, and report only its row count.

Also write `data/manifests/common_eval_events_<season>_no_qatar.csv`. It excludes races with a non-null `mandated_stint_limit_laps`, for the sensitivity check.

Report the counts for both versions per season.

## Part C — loading helpers (data only)

Create `src/data/loaders.py` with plain functions the student will call. These must not contain any modelling logic.

- `load_event_features(season, common_only=True, exclude_mandated=False)` returns `(X: DataFrame of feature columns only, y: Series, meta: DataFrame)`.
- `load_seq_windows(season)` returns `(X_seq, X_ctx, y_delta, y_lap_time, index_df)`.
- `load_rollout(season, common_only=True)` returns `(X_hist, X_ctx_step1, X_ctx_step2, future_lap_1, future_lap_2, target_pace_delta, index_df)`.
- `get_split(experiment)` returns the train and evaluate seasons, or the folds for `cv_2023_by_race`.

Every loader must:
- take column lists from `configs/feature_schema.json`, never hard-code them
- raise an error for season 2026 unless an explicit argument `authorize_holdout=True` is passed
- never return a target column inside `X`

## Part D — automated leakage and integrity audit

Create `src/validation/audit.py` that runs every check and exits non-zero if any fails:

1. No `race_id` appears in both train and evaluate for any experiment, and no race appears in two CV folds.
2. No target-block column appears in any feature list in the schema, in any loader output, or in any npz feature-name array.
3. Event feature columns, npz feature names and schema order all match.
4. Every event_id in the feature table, rollout set and common eval set exists in the event table for the same season.
5. Sequence windows: every history lap ends before the target lap starts, at most one pit jump per window, and no window has a target lap that is a pit-in or out-lap.
6. Rollout: for every included event, the history laps all have lap numbers below `pit_in_lap`, and `X_ctx_step2` contains no actual lap time from `future_lap_1`.
7. `circuit_prior_*` for season S uses only season S−1 events (recompute for a sample of 20 rows and compare).
8. `race_ctx_*`: for a sample of 20 events, recompute from source and confirm only stops whose second post-stop lap ended before the prediction time were used.
9. Nothing under `data/holdout/` was opened by any stage. Check the manifests and grep the code for holdout paths outside the guarded code.
10. Raw files still match the SHA-256 checksums in `data/manifests/download_manifest.csv`.

Write the results to `reports/leakage_audit.md` as a table of check, result and detail.

## Part E — one-command pipeline

Create `run_pipeline.py` at the repo root:

```
python run_pipeline.py --stages all
python run_pipeline.py --stages normalize clean extract features audit
python run_pipeline.py --stages features --seasons 2024
```

Stages, in order: `download`, `normalize`, `clean`, `extract`, `features`, `audit`. Default seasons: 2023, 2024 and 2025. 2026 is refused unless `--authorize-holdout` is passed, and that flag also prints a warning and appends a line to `data/manifests/holdout_access_log.csv`.

Then:
1. Rebuild 2023–2025 from `normalize` onward.
2. Confirm the outputs are byte-identical to the current `data/processed/` files, or explain any difference.
3. Record the time each stage took.

## Part F — documentation

- `reports/final_data_report.md`:
  - a short summary of all phases
  - final counts per season: laps, clean laps, candidates, verified swaps, eligible, evaluable, common eval set (with and without Qatar), sequence windows, rollout events
  - every design decision D-001 onwards, one line each
  - known limitations: missing 2025 race distances, Qatar stint limits, tyre-age semantics, the yellow-flag rule, the noise floor from Phase 06
- `README.md`: rewrite for someone landing on the GitHub repo. Include what REBOUND predicts, the target formula, the data source and licences (MIT for 2023–2024 and Apache-2.0 for 2025–2026 TracingInsights data, with attribution), how to rebuild with `run_pipeline.py`, the repo layout, and the current status: "data pipeline complete; models in progress". Claim no accuracy numbers.
- `docs/PROGRESS.md`: mark Phases 00–08 complete. Add a section "Handover to student" that lists the loader functions and the order of the student phases: 09 baselines, 10 ridge regression, 11 MLP, 12 backprop checks, 13 RNN, 14 LSTM, 15 evaluation, 16 2025 backtest, 17 2026 final.

## Tests

Add `tests/test_loaders.py` and `tests/test_audit.py`. Cover the 2026 refusal, no target columns in `X`, `common_only` filtering, fold disjointness, and the audit failing on a deliberately corrupted fixture. Run the full suite and report pass/fail/skip.

## Finish

Run `python src/validation/audit.py` and paste its output. Commit with the message `Phase 08: split manifests, loaders, leakage audit, one-command pipeline`. Stop. Do not write any baseline or model code.
