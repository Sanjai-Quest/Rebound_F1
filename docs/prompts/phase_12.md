# REBOUND — Phase 12: Lap-Level Models, Vanilla RNN, Rollout

Save as `docs/prompts/phase_12.md`. Paste into the VS Code agent:

> Execute Phase 12 exactly as written in docs/prompts/phase_12.md. Stop at its gate.

---

## Rules

Same as Phase 11:
- NumPy and pandas only, CPU only, fixed seeds.
- Data through the loaders, splits from the manifest.
- Every learned statistic is fitted on training data only.
- No 2025 or 2026.
- Never edit `docs/DECISIONS.md` or anything in `docs/prompts/`. The student supplies those files.

## Numbering note

The original plan had a separate "backprop checks" phase. Phase 11 already built the gradient checker, so the numbering is now:
- Phase 12: vanilla RNN plus the rollout machinery
- Phase 13: LSTM
- Phase 14: model selection

## Part 0 — MLP grid edge (quick)

Phase 11 chose H = 16 with weight decay 0.01: the smallest network and the strongest regularisation in the grid. A choice sitting on the edge of a grid means the best setting might lie outside it.

- Extend the Setup B grid with H ∈ {8, 16} × weight decay ∈ {0.03, 0.1}.
- Choose by the same 2023 validation races as before. Never by 2024.
- If the chosen configuration changes, re-run Setup B only and report the old and new 2024 numbers, including the paired difference vs Huber ridge.
- Stop there whatever the result. The MLP is not the focus of this phase.

## Part 1 — sequence preprocessing (`src/models/seq_preprocess.py`)

Fit on the training windows only:
- for each of the 15 step features, a median (for imputation) plus mean and std, computed over all steps of all training windows
- the same for the 10 context features
- a 0/1 missing-indicator step feature for every step feature with any NaN in training, and the same for context features
- report the NaN rate of each feature in training

Transform applies these to any window. Add a test that evaluation data never changes the fitted statistics.

## Part 2 — lap-level models

All lap-level models predict `y_delta` (target lap time − last history lap time) from `X_seq` + `X_ctx`.

**Lap-level baselines (`src/models/lap_baselines.py`):**
- **L0 persistence:** predict 0, meaning the next lap equals the last one.
- **L1 group median:** the training median of `y_delta` per group. Groups are no jump, jump inside the history (positions 1–4), and jump just before the target (position 5). For position 5, split further by new compound, falling back to the position-5 median when a group has fewer than 30 windows.

**Lap-level ridge (`src/models/lap_ridge.py`):** flatten the preprocessed `X_seq` (5 × steps), append `X_ctx`, then closed-form ridge with λ chosen from {0.1, 1, 10, 100, 1000} by the validation races.
- This is the control. It sees the same information as the RNN, but has no recurrence.

**Vanilla RNN (`src/models/rnn.py`):**
- Recurrence: `h_t = tanh(W_x x_t + W_h h_{t-1} + b_h)`, with h_0 = 0, over the 5 steps.
- Head: `ŷ = w_o · [h_5 ; ctx] + b_o`, a linear output on the final hidden state concatenated with the preprocessed context.
- Initialisation:
  - Xavier for `W_x`
  - orthogonal for `W_h`
  - `b_o` = the training median of `y_delta`
- Backprop through time written by hand, with no autograd. Clip the gradient norm at 5.0.
- Loss: Huber, δ = 0.5 s. Adam, learning rate 1e-3, batch 256, at most 100 epochs, early stopping with patience 10.
- Grid: H ∈ {16, 32} × weight decay ∈ {1e-4, 1e-3}. 5 seeds per configuration, and predictions averaged over the seeds.

**Validation for every lap-level model:** windows whose race is among the last 5 races of 2023 by date. The remaining 2023 windows are for training.

**Gradient check:** run the Phase 11 helper on the RNN (batch 3, 5 steps, 4 inputs, hidden 3, 2 context features), every parameter tensor, relative error < 1e-6. Plus a broken-gradient test that must fail.

## Part 3 — lap-level evaluation (2024 windows)

For L0, L1, lap ridge and the RNN, report MAE of `y_delta` on all 2024 windows, and separately for:
- `jump_position = 0` (normal laps inside a stint)
- `jump_position` 1–4
- `jump_position = 5` (first lap on new tyres, the rebound case)

Give n for each group. Add a race-level bootstrap CI for the overall MAE and for the position-5 MAE.

## Part 4 — rollout to pit-stop events (`src/models/rollout.py`)

Write a model-agnostic `rollout(model, preprocessor, X_hist, X_ctx_step1, X_ctx_step2, names)` that works with any lap-level model that has `.predict(X_seq, X_ctx)`.

**Step 1:**
- Feed `X_hist` and `X_ctx_step1` to the model → Δ₁.
- Predicted lap 1 = last history lap time + Δ₁.

**Step 2:**
- Drop the oldest history step and append a synthetic step for lap pit_out+1:
  - lap time = predicted lap 1
  - sector times = predicted lap 1 split in the same proportions as the last history lap's three sectors
  - `tyre_age_laps`, `stint_lap_index`, the compound fields, `fresh_tyre`, `lap_number` and `laps_since_prev_step` taken from `X_ctx_step1`
  - track temperature from `X_ctx_step1`
  - `gap_ahead_on_track_s` = the last history step's value
  - missing indicators = 0
- Feed it with `X_ctx_step2` → Δ₂.
- Predicted lap 2 = predicted lap 1 + Δ₂.

**Event prediction** = mean(predicted lap 1, predicted lap 2) − mean of the last 3 history lap times.

**Tests:**
1. **No leak:** change `future_lap_1` and `future_lap_2` in the data, and the rollout predictions must not change.
2. **Arithmetic check with an oracle:** a fake model that returns the true Δ₁ and Δ₂ for each event must reproduce `target_pace_delta` exactly (to 1e-9) on a fixture. This proves the bookkeeping is right.
3. A context-name mismatch raises an error instead of silently using the wrong columns.

**Run the rollout on the 2024 common set (Setup B)** with three lap-level models: L1, lap ridge and the RNN. Running ridge through the same rollout separates two questions: does training on laps help, and does recurrence help on top of that?

**Compare against the event-level models** from earlier phases (B1, Huber ridge, MLP) with the paired race-level bootstrap, 2000 resamples:
- RNN rollout vs B1
- RNN rollout vs Huber ridge
- RNN rollout vs lap-ridge rollout

Report with and without mandated-limit races.

No Setup A for sequence models: 22 folds × the grid × 5 seeds is too slow. Say so in the report.

## Part 5 — outputs

- `results/phase12_lap_level.csv`: lap-level MAE by model and jump group, with CIs.
- `results/phase12_rollout_setupB.csv`: event-level results for the three rollouts plus B1, Huber ridge and MLP. Columns: n, MAE with CI, RMSE, within 0.5 s, and paired differences vs B1, Huber ridge and lap-ridge rollout.
- `results/phase12_predictions_setupB.csv`: the Phase 11 predictions plus `rollout_l1`, `rollout_lap_ridge` and `rollout_rnn`, keyed by event_id. Earlier columns must be unchanged.
- `results/phase12_config_search.csv`.
- `reports/figures/phase12_rnn_training_curves.png`.
- `reports/phase12_rnn.md`:
  - the Part 0 result
  - the preprocessing NaN rates
  - the lap-level table
  - the rollout table
  - the rollout approximations listed plainly
  - a plain conclusion answering two questions: does lap-level training beat event-level ridge, and does recurrence beat lap ridge?
- Update `docs/PROGRESS.md`.

## Gate

Run the full pytest suite and `python src/validation/audit.py`. Commit with this message:

`Phase 12: lap-level baselines, lap ridge, vanilla RNN, rollout`

Then stop. In the final message, print:
- the Part 0 result
- the lap-level table (overall and position 5)
- the rollout table with the paired differences
- the RNN gradient-check maxima per parameter tensor
- runtimes
