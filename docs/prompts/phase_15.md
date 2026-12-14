# REBOUND — Phase 15: Headline Override, 2024 Error Analysis, Freeze, Train the Backtest Models

Save as `docs/prompts/phase_15.md`. Paste into the VS Code agent:

> Execute Phase 15 exactly as written in docs/prompts/phase_15.md. Stop at its gate.

---

## Rules

- NumPy for all model code, CPU only, fixed seeds.
- **2025 targets are still sealed.** This phase may *train* on 2023 + 2024, but it must not load, predict on or inspect any 2025 event, target or feature table. 2026 stays sealed.
- Never edit `docs/DECISIONS.md` or `docs/prompts/`. Never hand-edit `results/`. Never commit with a failing test.

## Part 1 — record the student's decision (D-008)

Add to `docs/PROJECT_CONTEXT.md` under Design decisions:

> D-008 (2026-12-14): The student overrides the Phase 14 headline rule before any 2025 data is touched. Headline model = **Huber ridge**, not BL-RNN. Reason: the rule picked BL-RNN on 2023's last 5 races (~80 stops, w = 0.5 at the edge of the grid), but on the 2024 validation season (441 stops), the season the split manifest reserves for model selection, BL-RNN is worse than Huber ridge by +0.045 s [+0.017, +0.075]. Both blends remain in the frozen set as comparisons and are scored on 2025.

## Part 2 — `configs/frozen_model.json`

Build it from `configs/frozen_model_proposal.json`, with the D-008 change applied:

| Role | Models |
|---|---|
| headline | Huber ridge |
| reference | B1 median |
| comparison | MLP, E1 event ridge, E2 event LSTM, RNN V4 rollout, LSTM V4 rollout, BL-E2 (w = 0.5), BL-RNN (w = 0.5) |

For each model, include:
- hyperparameters, feature list, target reference, seeds, blend weight where relevant
- the Setup B saved-model path
- the **exp2 retraining recipe:** train on the 2023 + 2024 common sets, with early stopping and validation on the last 5 races of 2024 by date, using the same hyperparameters and seeds. For Huber ridge and E1, use the same λ as in Setup B (no re-tuning).

At the top level, add:
- the current commit hash
- a `frozen_on` date
- `version: "model-v1"`
- the D-008 note
- the split rules, copied from the manifest

Add a test that `frozen_model.json` lists exactly these 10 models and that no hyperparameter differs from the proposal, except the headline role.

## Part 3 — 2024 error analysis (headline first)

On the 2024 common set, using the Setup B predictions already saved. No retraining.

1. **Huber ridge, permutation importance by feature group** (tyre, old stint, pit and out-lap, race context, weather): shuffle each group's columns together across events, 30 repeats with fixed seeds, and report the mean MAE increase and its spread.
2. **Error breakdown for Huber ridge, B1 and E2** (MAE, n, bias per group):
   - compound transition (groups with n ≥ 15)
   - circuit (sorted by Huber ridge MAE)
   - old tyre age bins: ≤10, 11–20, 21–30, >30
   - pit lap bins: ≤15, 16–30, 31–45, >45
   - `pit_window_yellow`
3. **Calibration for Huber ridge:** split events into 10 deciles of predicted value, and report mean predicted vs mean actual per decile. Add a residual-vs-prediction scatter.
4. **The 10 largest Huber ridge errors:** race, driver, laps, actual, predicted, and a one-line plain guess at the cause from the data (for example, "Monaco after the lap-1 red flag", "safety car two laps after the target window"). Only describe what the data shows.
5. **What the error means in race terms:** the target is a per-lap average over 2 laps, so the headline MAE means the predicted 2-lap time gain misses by about 2 × MAE seconds on average. State that number in plain words.

**Figures:**
- `reports/figures/phase15_permutation.png`
- `phase15_error_by_circuit.png`
- `phase15_calibration.png`
- `phase15_residuals.png`

Each must have labelled axes with units and n.

## Part 4 — train the backtest models (exp2), without touching 2025

- Following the recipe in `frozen_model.json`, train all 10 models on 2023 + 2024. Save them to `models/exp2/<name>/`, with `config.json` tracked and weights untracked, as in D-007.
- Blends combine the exp2 Huber ridge with the exp2 E2 or RNN V4 at the frozen w = 0.5.
- Record training time per model.
- Add a test that the exp2 training code never opens a path containing `2025` or `holdout`: monkeypatch the loaders to raise on those seasons.
- **Do not predict anything for 2025.**

## Part 5 — freeze

- Run the full pytest suite and the audit.
- Commit with this message:

  `Phase 15: D-008 headline override, 2024 error analysis, model-v1 freeze, exp2 models trained`

- Then create the git tag `model-v1` on that commit.

## Outputs

- `configs/frozen_model.json`
- `results/phase15_permutation.csv`, `results/phase15_error_breakdown.csv`, `results/phase15_calibration.csv`, `results/phase15_top_errors.csv`
- the four figures above
- `models/exp2/*/config.json`
- `reports/phase15_error_analysis.md`, with:
  - D-008
  - the frozen set
  - every Part 3 table and figure, each with a 2–3 sentence plain reading
  - the race-terms sentence
  - exp2 training times
- Update `docs/PROGRESS.md`.

## Gate

`pytest -q` must report 0 failed and the audit must pass 10/10, before the commit and the tag.

Stop after tagging. In the final message, print:
- the frozen set (role, model and key hyperparameters)
- permutation importance
- the top lines of each error breakdown
- calibration (all 10 deciles)
- the 10 largest errors
- the race-terms sentence
- exp2 training times
- the commit hash and tag
- the pytest summary
