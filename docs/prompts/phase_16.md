# Phase 16: The 2025 backtest

## Where we are

`model-v1.1` (`69b9895`) is the frozen model set: nine exp2 models trained on 2023 + 2024, with weights and SHA-256 hashes in `models/exp2/MANIFEST.json`. Huber ridge is the headline model and B1 is the reference (D-008). This phase scores those frozen models on 2025, **once**, and reports what happened.

Everything about how 2025 is scored and judged is decided in this file and committed before any 2025 data is opened. That commit is the proof that the results didn't shape the method.

## Hard rules

- No model is refit, retuned, added, removed or swapped. The nine models and their weights are exactly what `MANIFEST.json` says.
- Nothing is fit on 2025 rows: no scaler, imputer, encoder, median, blend weight or threshold. 2025 rows are only transformed with stored training-time preprocessors and then predicted.
- 2025 predictions are produced once. After `results/phase16_predictions_2025.csv` exists, no change to code, data or models may alter it. If something looks wrong after scoring, report it. Don't fix it and rerun.
- The headline stays Huber ridge whatever the 2025 numbers show. Results are reported as they are, good or bad.
- No 2025 file is opened before Step 3. Steps 0–2 use 2023/2024 only.
- Stage files by name. Never `git add -A`.
- If a stop condition below triggers, stop and report. Don't work around it.

## Step 0: Pre-registration commit (no 2025 access)

1. Append the three entries in `docs/prompts/phase_16_decisions.md` (D-011, D-012, D-013) to the end of `docs/DECISIONS.md` verbatim. Keep `phase_16_decisions.md` as it is.
2. Commit only `docs/prompts/phase_16.md`, `docs/prompts/phase_16_decisions.md` and `docs/DECISIONS.md`:
   `Phase 16 pre-registration: 2025 scoring protocol, metrics, Monaco sensitivity`
3. Tag that commit `prereg-2025`. Print the commit hash and timestamp.

## Step 1: Reference-pace check (2023/2024 only)

The Phase 15.1 out-lap list showed laps under safety car (116–121 s), restart laps and in-laps in the prior stint for Monaco stops. We need to know whether any of these feed into `previous_mean_pace` or the target's reference pace.

Report:

1. The exact code path (file, function, line numbers) that computes `previous_mean_pace`, `old_stint_clean_laps`, and the reference pace used in the target.
2. Which lap types are excluded from each: lap 1, in-lap, out-lap, SC/VSC laps, red-flag laps, yellow-flag laps, the first lap after an SC/VSC/red period ends, and laps flagged as inaccurate or deleted.
3. For BOT and SAR at Monaco 2024: the list of laps that actually went into the reference, and the resulting value.
4. Across all 2023 + 2024 events: how many have at least one in-lap, out-lap, lap 1, SC/VSC or red-flag lap in the reference, plus the mean and max difference between the current reference and a reference recomputed without those laps. Yellow-flag and restart laps: report counts only.

**Stop condition.** If the in-lap, out-lap, lap 1, SC/VSC laps or red-flag laps go into the feature reference or the target reference for any event, stop here. Don't fix it and don't open 2025. Report the numbers from item 4. Fixing it changes features and targets, which means retraining and a new freeze (`model-v2`), and that's my decision.

If the check passes, write the findings to `reports/phase16_reference_pace_check.md` and continue.

## Step 2: Prove the scoring path before using it (2023/2024 only)

1. `git diff model-v1.1 HEAD -- models/exp2 src/models src/data configs/frozen_model.json` must be empty. If it isn't, stop.
2. Recompute every hash in `MANIFEST.json` and confirm they match.
3. Write a single scoring function in `experiments/run_phase16.py` that, given a season and a model directory, loads all nine models, builds that season's inputs with the existing pipeline, and returns one prediction column per model. The blends must take their component predictions from the component paths recorded in their configs.
4. **Reproduction check:** run that function with the Setup B models (`models/setupB/`) on 2024 and compare with `results/phase13_predictions_setupB.csv`. Every one of the nine columns must match to max abs diff < 1e-9. If a column can't be reproduced, stop and report which one and by how much. This proves the scoring path is the same one that produced the 2024 numbers.
5. **No-fit guard:** during scoring, patch the `fit` methods of `RidgePreprocessor`, `SequencePreprocessor` and every model class so they raise. Add a test that scoring 2024 with the guard on works, and that calling any `fit` under the guard raises.

## Step 3: Score 2025, once

1. Build 2025 inputs with the existing pipeline at this commit, with no code changes. If processed 2025 files already exist, check they were produced by the current pipeline (same columns and schema as 2023/2024). If they don't exist, generate them with the same code used for 2024. Use the same common-event definition as 2023/2024 (`common_only=True`).
2. Before scoring, report: number of 2025 races, events, sequence rows, and any race missing or dropped, with the reason. Don't report any target statistics yet.
3. Run `python experiments/run_phase16.py --score-2025` with the no-fit guard on. Write `results/phase16_predictions_2025.csv` with: event_id, race_id, driver_id, the actual target, and one column per model. Compute its SHA-256 and print it.
4. **Crash rule:** if the run fails *before* the predictions file is written, you may fix data-loading or plumbing bugs (paths, dtypes, missing columns), but not anything that changes features, targets, preprocessing or models. Log every failed attempt and every fix in `reports/phase16_run_log.md`. If a fix would touch features, targets or models, stop and ask.
5. Commit the predictions file and run log right away, before computing any metrics:
   `Phase 16: 2025 predictions from model-v1.1 (scored once)`

## Step 4: Metrics, exactly as pre-registered

All metrics are computed from the committed predictions file. Units are seconds per lap unless stated.

**Official result (D-012):**
- MAE of Huber ridge and B1 on all 2025 common events.
- Race-level bootstrap (resample races with replacement, 2,000 repetitions, seed 0): 95% CI for each model's MAE, and for the difference MAE(Huber) − MAE(B1).
- Verdict, using exactly one of these sentences:
  - "Huber ridge beat B1 on 2025: the 95% CI of the MAE difference is entirely below zero."
  - "Huber ridge did not clearly beat B1 on 2025: the 95% CI of the MAE difference includes zero."
  - "Huber ridge was worse than B1 on 2025: the 95% CI of the MAE difference is entirely above zero."

**Secondary:**
- All nine models: MAE, RMSE, median absolute error, mean bias (predicted − actual), each with race-bootstrap 95% CI for MAE. Rank by MAE.
- Side-by-side table: each model's 2024 Setup B MAE and its 2025 exp2 MAE, plus the change.
- Per-race MAE for Huber, B1 and E2.
- The Phase 15 breakdowns (compound transition, circuit, old tyre age, pit-in lap, pit-window yellow), with the n ≥ 20 ranking rule and small groups listed separately.
- Huber calibration by prediction decile.
- Top 10 Huber errors with recorded context only (same format as Phase 15).
- Race-time reading: what Huber's 2025 MAE means for the predicted two-lap time gain.

**Sensitivity (D-013), labelled "sensitivity, not the official result":**
- Every official and secondary model-level number above, recomputed without Monaco 2025.

Figures in `reports/figures/phase16_*.png`: 2024 vs 2025 MAE by model with CIs, per-race MAE, calibration, residual distribution. Label every axis with units.

Write `reports/phase16_backtest.md`: official verdict first, then secondary results, then sensitivity, then the reference-pace check summary. Plain language. No explaining away bad results. If something looks off, say what and leave it.

## Step 5: Progress and gate

1. Update `docs/PROGRESS.md` with a Phase 16 row and summary: official verdict, Huber and B1 MAE with CIs, test count, audit result, commit hashes.
2. Run `pytest -q` (all pass) and `python src/validation/audit.py`, **unmodified**, which now reads 2025 as designed (10/10).
3. Confirm `results/phase16_predictions_2025.csv` still has the SHA-256 printed in Step 3.
4. Commit by name:
   `Phase 16: 2025 backtest results, metrics, sensitivity, report`
5. Tag it `backtest-2025`.

## Final report

Give me:

- The `prereg-2025` commit hash and timestamp.
- Step 1 findings in full.
- The Step 2 reproduction result for all nine columns.
- 2025 race and event counts, and anything dropped.
- The predictions file SHA-256 and the run log (even if empty).
- The official verdict sentence with the numbers behind it.
- The nine-model 2025 table and the 2024-vs-2025 comparison.
- The without-Monaco sensitivity table.
- Tests, audit, final commit hash and tags.
