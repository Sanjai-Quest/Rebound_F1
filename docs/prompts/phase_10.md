# REBOUND — Phase 10: Ridge Regression, Paired Comparison, Circuit-Prior Fix

Save as `docs/prompts/phase_10.md`. Paste into the VS Code agent:

> Execute Phase 10 exactly as written in docs/prompts/phase_10.md. Stop at its gate.

---

## Rules

Same as Phase 09:
- NumPy and pandas only, CPU only, fixed seeds.
- Data through the loaders, splits from the manifest.
- Statistics fitted on training data only.
- No 2025 or 2026.

2024 may be inspected freely; it's the validation season.

## Why this phase has three parts

Phase 09 showed two problems besides the baseline numbers:

1. **Overlapping CIs on their own can't separate models.** In Setup B, all four non-zero baselines sit between 0.634 and 0.639 s, and their CIs overlap almost completely. Those intervals are wide because some races are hard for every model. The fair test is a **paired** one: resample races, and compute the *difference* in MAE between two models on the same events each time. That interval is much narrower.
2. **The circuit prior is contaminated at Qatar.** The 2024 Qatar events take their prior from 2023 Qatar, a race with a forced 18-lap stint limit, which is not comparable. The same problem hits 2025 in reverse: 2025 Qatar had a 25-lap limit and would take its prior from an unlimited 2024 race.
3. **2024 looks harder than 2023.** B1 scores 0.541 s inside 2023 but 0.639 s on 2024. We need to know whether that's a level shift (2024 stops gain more or less on average) or just more spread.

## Part 1 — paired comparison (`src/models/metrics.py`)

Add `paired_race_bootstrap_diff(y, p_a, p_b, race_ids, n=2000, seed=0)`:
- Each resample draws races with replacement, like `race_bootstrap_ci`.
- For each resample, compute `MAE(p_a) − MAE(p_b)` on the same resampled events.
- Return `(mean_diff, low, high, share_of_resamples_where_a_is_better)`. Negative means `a` is better.

Tests:
- identical predictions give a difference of 0 with a zero-width interval
- a model that is strictly better on every event has `high < 0`
- results are reproducible with the same seed

From this phase on, every model comparison reports the paired difference against **B1** (reference) and against the **best baseline** in that setup. Re-run Phase 09's baselines through it too, so we know whether B3 really beats B1.

## Part 2 — circuit-prior fix (D-005)

In `src/data/build_features.py`, change only the `circuit_prior_*` rule:

> `circuit_prior_n` and `circuit_prior_median_delta` are NaN when **either** the current race **or** the prior-season race at that circuit has a non-null `mandated_stint_limit_laps` in `configs/race_flags.json`.

Both facts are known before the race, so this adds no leak.

Then:
- Record D-005 in `docs/PROJECT_CONTEXT.md`: "Circuit prior is not used across races with mandated stint limits, because forced-stint races are not comparable to normal ones."
- Rebuild features for 2023, 2024 and 2025 with `run_pipeline.py --stages features audit`. 2025 is structural only, as always.
- Report exactly which event rows changed (expected: only 2024 Qatar and 2025 Qatar events) and confirm nothing else in any output changed. Use a value-level diff, as in Phase 08.1.
- Update the test for `circuit_prior_*` to cover the new rule.
- Re-run B3 in Setup B and report its old and new MAE.

## Part 3 — 2024 shift diagnostics (2023 vs 2024 only)

In `reports/phase10_ridge.md`, add a short section:
- the target median and IQR for the 2023 common set vs the 2024 common set
- B1's mean signed error on 2024 (its bias): positive means it predicts too small a gain
- B1's 2024 MAE split by circuit, sorted, with n per circuit
- a two-sentence plain reading: a level shift, more spread, or a few bad circuits?

## Part 4 — ridge regression (`src/models/ridge.py`)

### Model
- Closed form: `w = (XᵀX + λI)⁻¹ Xᵀy`, with no penalty on the intercept.
  - Solve with `np.linalg.solve`, not by inverting the matrix.
- Also a **Huber ridge** variant fitted by iteratively reweighted least squares:
  - δ = 0.5 s
  - start from the plain ridge solution
  - at most 50 iterations, stopping when the largest weight change < 1e-6
  - the same λ penalty

### Preprocessing (fitted inside every training fold, then applied to that fold's evaluation rows)
1. Median imputation for every numeric feature.
2. A 0/1 missing-indicator column for every feature that had any NaN in the training fold.
3. Drop any feature that is constant, or entirely NaN, in the training fold. Record which ones were dropped per fold.
4. Standardise (subtract the training mean, divide by the training std).

### Features
- Every column in the schema's event `feature` group.
- `circuit_prior_*` will be all NaN in the 2023 training data, so rule 3 drops it automatically in Setup A and Setup B. State this in the report.

### Choosing λ
- Grid: {0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000}.
- **Setup A (2023 LORO):** nested. For each outer held-out race, choose λ by inner leave-one-race-out on the remaining 21 races, then refit on all 21 and predict the held-out race.
- **Setup B (2023 → 2024):** choose λ by leave-one-race-out inside 2023, refit on all of 2023, predict 2024.
- Report the λ chosen (Setup B) and the spread of λ across outer folds (Setup A).

### Feature-group ablation
On Setup A, with plain ridge, drop one group at a time and report MAE and the paired difference against full ridge. Groups:
- tyre
- old-stint (previous laps, stint loss, degradation slope)
- pit and out-lap
- race context
- weather

### Coefficients
Fit plain ridge on all of 2023 with the Setup B λ, and report the 15 largest standardised coefficients with their signs. Add a one-line plain reading of each of the top 5. Example: "longer old-stint loss → bigger predicted gain".

### Tests
- with λ → 0, ridge matches `np.linalg.lstsq` on a well-conditioned fixture
- preprocessing statistics are computed from training rows only: changing evaluation rows doesn't change the fitted mean, std or medians
- Huber with a very large δ matches plain ridge
- the missing-indicator columns appear only for features with training NaNs

## Part 5 — outputs

- `results/phase10_setupA.csv`, `results/phase10_setupB.csv`: rows for B1, the best baseline, ridge and Huber ridge, with and without Qatar. Columns:
  - n, MAE, MAE CI, RMSE, within 0.5 s
  - paired difference vs B1 (mean, CI, share better)
  - paired difference vs best baseline
- `results/phase10_predictions_setupB.csv`: append ridge and Huber ridge predictions to the Phase 09 predictions file, keyed by event_id.
- `results/phase10_ablation_setupA.csv`.
- `reports/phase10_ridge.md`, containing:
  - the D-005 change and which rows it affected
  - the shift diagnostics
  - both result tables with paired differences
  - chosen λ values
  - the ablation table
  - top coefficients
  - a plain conclusion: does ridge beat B1 with a paired CI entirely below 0?
- Update `docs/PROGRESS.md`.

## Gate

Run the full pytest suite and `python src/validation/audit.py`. Commit with this message:

`Phase 10: paired comparison, D-005 circuit prior, ridge regression`

Then stop. In the final message, print:
- the Setup B table (MAE with CI and paired difference vs B1, both Qatar settings)
- the Setup A table in the same form
- the shift diagnostics summary
- the changed-rows list from D-005
