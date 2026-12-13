# REBOUND — Phase 06: Exploratory Data Analysis (2023 only)

Save this file as `docs/prompts/phase_06.md`. Paste the line below into the VS Code agent only after Phase 04R is reviewed:

> Execute Phase 06 exactly as written in docs/prompts/phase_06.md. Stop when it is complete.

---

## Goal

Understand the 2023 data well enough that the student can choose baselines and model inputs with evidence instead of guesses. This phase describes the data. It does not predict anything.

Two views of the same season, because of decision D-001 in `docs/PROJECT_CONTEXT.md`:

- **Event view:** the 380 evaluable pit-stop events in `rebound_events_2023.csv` (or whatever count Phase 04R produced).
- **Lap view:** clean racing laps in `canonical_laps_2023.csv`, which the future LSTM will train on.

## Scope

- 2023 only for anything that looks at lap times, targets or relationships.
- 2024: row counts, missing-value rates and category counts only. No target values, no lap-time distributions, no plots of pace.
- 2025 and 2026: do not open.
- No model fitting of any kind: no regression, no baselines, no MAE numbers. The two exceptions are written out in Part B (a smooth curve per stint to measure noise, and per-stint slopes to describe degradation). Both are descriptive and must not be scored against the target.

## Part A — event view (2023)

1. **Funnel.** Candidates → verified swaps → eligible → evaluable, as one horizontal bar chart with counts.
2. **Target.** Histogram of `target_pace_delta` with n, mean, median, std, 1st/5th/95th/99th percentiles, and share below zero. List the 10 most extreme events (both tails) with race, driver, laps and the five lap times, then say for each whether it looks like a real racing situation or a data problem, and why.
3. **By compound change.** Counts per old→new transition. Box plot of the target per transition, showing n on each box. Do not interpret groups with fewer than 15 events. Say so on the chart.
4. **By race.** Box plot of the target per race, sorted by median. Report what share of target variance is explained by race means.
5. **Candidate inputs against the target**, each as a scatter plot with n and Spearman correlation: `old_tyre_age`, `replacement_tyre_age`, `stint_loss_s`, `gap_ahead_at_outlap_s`, `race_ctx_median_delta` (only where `race_ctx_n > 0`), `track_temp_asof` at the out-lap, `pit_in_lap`. Use Spearman, not Pearson, because the target has heavy tails.
6. **Fresh vs used** replacement sets: counts and target medians.
7. **Who dominates the data.** Events per team and per driver. Flag any team with more than 15% of events.

## Part B — lap view (2023)

1. **Noise floor.** For every stint with at least 8 clean laps, fit a quadratic in lap number to its clean laps and collect the residuals. Report the std and the robust sigma (1.4826 × MAD), plus a residual histogram. Then work out the noise this implies for a 3-lap vs 2-lap average target: robust sigma × sqrt(1/3 + 1/2). Explain in two sentences what that means for any future model.
2. **Warm-up.** For stints that start with a pit stop, take the median of (lap time − the stint's best clean lap) at `stint_lap_index` 2, 3, 4, 5, 6, 8 and 10, split by compound. Plot it as a line per compound with n at each point. This is the "rebound curve" the project is named after.
3. **Degradation.** For stints with at least 10 clean laps, the slope of lap time against `stint_lap_index` (seconds per lap), by compound and by circuit. Show these as described distributions, not as predictions.
4. **Sequence coverage.** Histogram of clean-run lengths inside stints, so we know how many samples a 5-lap, 8-lap or 10-lap history window would give. Report the three counts.
5. **Traffic.** Distribution of `gap_ahead_on_track_s` on clean laps, and the median lap-time difference against the stint's smooth curve for gap < 1.0 s, 1.0–2.0 s and > 2.0 s.

## Part C — 2024 structural check

For 2024: row counts, clean-lap share, `clean_fail_reason` counts, event funnel counts, and missing-value rates per column, side by side with 2023. Nothing involving lap times or the target.

## Output

- `src/analysis/eda_2023.py`: one script that produces every number and figure. Running it twice must give identical output.
- `reports/figures/eda_*.png`: every chart has a title, axis labels with units, and n where relevant.
- `reports/eda_report.md`: each section has its figure, the numbers, and two to four plain sentences on what the figure shows. Say "associated with", never "causes". Add a final section, "Open questions for modelling", listing at most six questions the data raised. Do not answer them.
- `notebooks/03_eda_2023.ipynb`: loads the processed files and displays the saved figures, with markdown cells explaining each one for a beginner. Execute it once and save the outputs.
- `tests/test_eda.py`: checks that the script refuses to read 2025 or 2026 paths and that the noise-floor function returns the right sigma on a synthetic stint with known noise.
- Updated `docs/PROGRESS.md`.

Run the full pytest suite and paste the summary line. Do not commit. Stop after Phase 06.
