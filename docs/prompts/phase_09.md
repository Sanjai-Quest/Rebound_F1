# REBOUND — Phase 09: Rule Update, Metrics and Baselines

Save as `docs/prompts/phase_09.md`. Paste into the VS Code agent:

> Execute Phase 09 exactly as written in docs/prompts/phase_09.md. Stop at its gate.

Start only after Phase 08.1 has reported no value differences.

---

## Rules (apply to this and every later phase)

- NumPy and pandas only. No scikit-learn, PyTorch, TensorFlow or JAX. CPU only.
- Load data only through `src/data/loaders.py`. Take splits only from `configs/split_manifest.json`.
- Fit every learned statistic (medians, scalers, imputers) on the training part of each split only.
- Fix every random seed.
- Report every MAE with a race-level bootstrap 95% CI.
- Report every result twice: on the common evaluation set, and on the `_no_qatar` version.
- Do not load 2025 or 2026 in this phase.
- Do not edit `docs/prompts/`. Record amendments in `docs/PROGRESS.md`.

## Part 1 — record D-004

- Add to `docs/PROJECT_CONTEXT.md`, under Design decisions:
  > D-004 (2026-12-13): From Phase 09 the agent implements and trains models under the same data rules. The student reviews and approves at each gate.
- Update `AGENTS.md` and `.github/copilot-instructions.md`. Remove the rule saying the student writes all models, and keep every data-integrity rule word for word.

## Part 2 — `src/models/metrics.py`

Write these functions, NumPy only:

| Function | Returns |
|---|---|
| `mae(y, p)` | mean absolute error |
| `rmse(y, p)` | root mean squared error |
| `median_ae(y, p)` | median absolute error |
| `within(y, p, tol)` | share of predictions with \|y − p\| ≤ tol |
| `race_bootstrap_ci(y, p, race_ids, n=1000, seed=0)` | `(low, high)` 95% interval for MAE |

The bootstrap resamples **races** with replacement, not events. Each resample takes every event from the chosen races, including repeats when a race is drawn twice.

Tests in `tests/test_metrics.py`:
- a perfect prediction gives 0 for `mae`, `rmse` and `median_ae`
- `mae` and `rmse` match hand-computed values on 4 numbers
- `within` on a hand case
- the bootstrap gives the same interval with the same seed, and a different one with a different seed
- the bootstrap really resamples races: build a fixture where one race has huge errors, and check the interval is wider than a fixture where errors are spread evenly

## Part 3 — baselines (`src/models/baselines.py`)

Each baseline gets a training DataFrame (features and target) and returns predictions for the evaluation DataFrame.

| Name | Prediction |
|---|---|
| B0 zero | 0 for every event |
| B1 median | median of the training targets |
| B2 transition | median of training targets with the same `transition`. If that group has fewer than 10 training events, or doesn't exist, use B1 |
| B3 circuit prior | `circuit_prior_median_delta` where it's not NaN, else B1 |
| B4 race context | `race_ctx_median_delta` where `race_ctx_n >= 3`, else B1 |

Unit tests for each:
- B2's fallback kicks in below 10 events
- B3 and B4 fall back correctly on NaN
- none of them read target values from the evaluation rows

That last test should pass evaluation rows whose target is set to NaN and check the predictions don't change.

## Part 4 — experiments (`experiments/run_baselines.py`)

**Setup A: leave one race out inside 2023**
- Splits from `get_split("cv_2023_by_race")`, data from `load_event_features("2023", common_only=True)`.
- For each fold, fit on the other 21 races and predict the held-out race. Collect out-of-fold predictions for every event, then compute the metrics once over all of them.
- Skip B3 here, because `circuit_prior_*` is all NaN in 2023. Say so in the report.

**Setup B: exp1_dev**
- Train on the 2023 common set and evaluate on the 2024 common set.
- All five baselines.

**Both setups,** each run twice: `exclude_mandated=False` and `exclude_mandated=True`.

Metrics per baseline: n, MAE, MAE 95% CI, RMSE, median AE, within 0.25 s, within 0.5 s, within 1.0 s.

## Part 5 — outputs

- `results/phase09_setupA.csv` and `results/phase09_setupB.csv`, one row per baseline and Qatar setting.
- `results/phase09_predictions_setupB.csv`: event_id, race_id, actual target, and each baseline's prediction, for the 2024 common set. Later phases reuse this for paired comparisons.
- `reports/phase09_baselines.md`:
  - both result tables
  - a short plain reading: which baseline is best in each setup, whether the CIs overlap, and whether removing Qatar changes the ranking
  - the bar every later model must beat: the best baseline's MAE in Setup B, with its CI
- Update `docs/PROGRESS.md`.

## Gate

Run the full pytest suite and report pass/fail/skip. Commit:

`Phase 09: D-004, metrics, baselines`

Then stop. In your final message, print both result tables (MAE with CI, both Qatar settings) and the bar for Phase 10.
