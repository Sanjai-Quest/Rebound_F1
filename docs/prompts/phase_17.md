# Phase 17: Model X-Ray, why the sequence models fell short, and the final write-up

## Where we are

Phase 16 is done and tagged `backtest-2025` (`aa9e833`). Huber ridge beat B1 on 2025 (MAE 0.522 vs 0.664 s/lap, race-bootstrap 95% CI of the difference −0.193 to −0.094). The from-scratch RNN and LSTM models barely beat the median baseline, and blending them into Huber made it worse.

This phase explains the results and packages the project. Nothing in it changes a model or a frozen file, and nothing is fit on 2025.

## Hard rules

- No model is retrained, retuned or added for 2025. The frozen `model-v1.1` set and `results/phase16_predictions_2025.csv` are read-only.
- 2025 analysis uses only the committed predictions file. Check its SHA-256 against `results/phase16_predictions_2025.sha256` before reading it and stop if they differ.
- Any new training (the learning curve in Step 3) uses 2023 → 2024 (Setup B) data only. 2025 is never part of a fit.
- The 2026 holdout stays sealed. No 2026 file is opened, listed or loaded.
- `git diff model-v1.1 HEAD -- models/exp2 src/models src/data configs/frozen_model.json` must stay empty.
- Stage files by name. Never `git add -A`.

## Step 0: Commit the pending docs

1. Commit the uncommitted Phase 16 entry in `docs/PROGRESS.md` on its own: `Progress: Phase 16 summary`.
2. Append the entries in `docs/prompts/phase_17_decisions.md` (D-016, D-017, D-018) to the end of `docs/DECISIONS.md` verbatim. Commit `docs/prompts/phase_17.md`, `docs/prompts/phase_17_decisions.md` and `docs/DECISIONS.md`: `Phase 17 prompt and decisions D-016 to D-018`.

## Step 1: Model X-Ray on 2025 (descriptive only)

Write `experiments/run_phase17.py`. All Step 1 outputs come from the committed 2025 predictions file.

For each of the nine models, report:
- MAE, RMSE, mean bias, and the standard deviation of its predictions next to the standard deviation of the actual target.
- The min and max prediction next to the min and max actual.
- Pearson correlation between prediction and actual, and R² against the actual.
- The calibration slope: the coefficient from regressing actual on prediction (1.0 means well spread; well below 1 means the model is overconfident; well above 1 means it's too timid).

Then:
- A 9×9 correlation matrix of the models' predictions.
- Pairwise disagreement: the mean absolute difference between each pair of models' predictions.

**Six example stops, chosen by fixed rules** (no hand-picking):
1. The stop where Huber's absolute error is closest to its median absolute error (a typical stop).
2. Huber's largest absolute error.
3. The stop with the biggest disagreement between Huber and RNN V4 (|huber − rnn_variant|).
4. The stop with the most negative actual (biggest real gain).
5. The stop with the most positive actual (slower after the stop).
6. The Monaco 2025 stop with Huber's largest absolute error.

If two rules pick the same stop, take the next one by the same rule. For each stop show: race, driver, laps, actual, and all nine predictions, plus the recorded context (tyre age, compounds, out-lap delta, flags) in the same style as the Phase 15 top-errors table. Describe recorded features only. No guessing at causes.

Figures (`reports/figures/phase17_*.png`, axes labelled with units):
- Prediction distribution per model next to the actual distribution (box or violin).
- Predicted vs actual scatter for Huber, MLP, E2, RNN V4 and B1, with the y = x line.
- The six example stops: one panel each, actual marked, nine model predictions as points.
- The prediction correlation matrix as a heatmap.

## Step 2: Why the sequence models fell short (diagnostics, no retraining)

Collect evidence for and against each explanation below. Report numbers, then one plain sentence per explanation saying whether the evidence supports it, contradicts it, or is unclear.

1. **Shrinkage to the mean.** Compare each sequence model's prediction spread and calibration slope from Step 1 with Huber's. If the sequence models' predictions sit close to the training median, they're acting like B1.
2. **Early stopping stops too early.** Report the best epochs from the model-v1.1 configs (Phase 15.1: LSTM V4 mostly 3, E2 3–8, RNN V4 2–10). Plot the saved validation curves if training histories were stored. If not, say so; don't retrain to get them.
3. **The signal is in one feature that the linear model gets directly.** Use the Phase 15 permutation result (old-stint pace 0.138 s; everything else under 0.02 s). Report whether the sequence models' inputs include old-stint pace as a direct input or only through the lap sequence.
4. **Not enough data.** Report training sizes (events and sequence rows) for each model. The learning curve in Step 3 tests this directly.
5. **The rollout adds error.** For RNN V4 and LSTM V4, compare step-1 and step-2 rollout errors on 2024 using the saved Setup B models, if the rollout exposes per-step predictions. If it doesn't, say so.

## Step 3: Learning curve on development data (2023 → 2024 only)

This answers "would more data have helped the sequence models?" without touching 2025.

- Models: Huber ridge, MLP, E2 event LSTM, RNN V4 rollout. Leave out LSTM V4 because it's too slow; say so in the report.
- Training fractions: 25%, 50%, 75%, 100% of 2023 training races, sampled by race (whole races, never single events), fixed seed 0. Each smaller set must be a subset of the next larger one.
- Same hyperparameters as model-v1.1. Same early-stopping rule as Setup B. Preprocessing fit on each subset's training rows only.
- Seeds: 3 per point for MLP, E2 and RNN V4 (seeds 0–2), averaged the same way as the frozen models (per seed, then average for the recurrent model).
- Evaluate on all 2024 common events. Report MAE per model per fraction, and plot it.
- Before running, estimate total run time from Phase 15 training times and print it. If it's over 45 minutes, stop and ask.
- Save nothing to `models/`. Write results to `results/phase17_learning_curve.csv`.

Reading guide for the report: if the sequence models' MAE is still falling steeply at 100% while Huber's is flat, more data would likely help them. If all curves are flat, data size isn't the main problem.

## Step 4: Final results document

Write `reports/final_results.md`. This is the one document someone reads to understand the project's outcome. Sections:

1. **The question:** predicting how much faster (or slower) a driver's first two laps after a pit stop are than the three laps before it, in seconds per lap.
2. **The answer:** the official 2025 verdict sentence and numbers, then one paragraph on what it means in race terms.
3. **All nine models:** the 2025 table, the 2024 vs 2025 comparison, and the without-Monaco sensitivity table.
4. **Model X-Ray:** the main findings from Step 1, with figures.
5. **Why the sequence models fell short:** the Step 2 verdicts and the Step 3 learning curve.
6. **How the result was protected:** the freeze (model-v1, model-v1.1 and why it was reissued), pre-registration (prereg-2025), the one-shot scoring with the committed hash, D-014 being superseded by D-015, and the owner-run scoring. Link the commits and tags.
7. **Known limitations:** dry races only (Australia and Britain excluded as wet); Miami 2025 excluded for stint-boundary problems in the 2025 data; Monaco's managed pace (2024) and two-stop rule (2025); restart laps counted in old-stint clean-lap lists (176 memberships in 2023/2024, report-only from Phase 16); small data (790 training events); 2026 not yet tested.
8. **What I'd try next:** three or four concrete ideas that follow from the evidence. Each must point to a finding above.

Writing style for this document and the README: plain, direct sentences. No marketing language ("powerful", "cutting-edge", "seamless", "robust"). No filler openings or summaries that repeat what was just said. Numbers always with units. Say clearly where the sequence models lost. Don't soften it.

## Step 5: README

Rewrite `README.md` for someone landing on the repo for the first time:

1. One-paragraph description of REBOUND and why the question matters in race strategy.
2. The headline result in two or three sentences, with the 2025 numbers.
3. A small results table (all nine models, 2025 MAE).
4. How it works: data source, the event definition, features (grouped), the nine models in one line each, and the evaluation setup (train 2023, tune on 2024, freeze, score 2025 once).
5. How the result was protected, in three to five bullets.
6. How to reproduce: environment setup, the pipeline command, the training command, the tests and audit, and the Phase 16 scoring commands (noting they refuse to rerun once predictions exist).
7. Repo layout: the main folders, one line each.
8. Limitations: link to the section in `reports/final_results.md`.
9. Links to `reports/final_results.md`, `docs/DECISIONS.md` and `docs/PROGRESS.md`.

Every command in the README must be one that exists in the repo. Check each one.

## Step 6: Gate

1. Update `docs/PROGRESS.md` with a Phase 17 row and short summary.
2. `pytest -q` (all pass). Add tests for: the example-stop selection rules (deterministic, no duplicates), the calibration-slope calculation on a toy case, the learning-curve race subsets (nested, race-level, seed-fixed), and the hash check refusing a modified predictions file.
3. `python src/validation/audit.py` (10/10).
4. Confirm the frozen diff is empty and the predictions file hash still matches.
5. Commit by name: `Phase 17: model X-ray, sequence-model diagnostics, learning curve, final results, README`.
6. Tag it `results-v1`.

## Final report

Give me:
- Step 1: the nine-model table (including spread, correlation and calibration slope) and the six example stops.
- Step 2: the five explanations, each with its numbers and one-line verdict.
- Step 3: the learning-curve table and total run time.
- The README's headline paragraph, as written.
- Tests, audit, commit hash and tag.
