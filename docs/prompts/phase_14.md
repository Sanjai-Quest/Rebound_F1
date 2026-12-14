# REBOUND — Phase 14: X-Ray Fix-ups, Saved Models, Blend Test, Freeze Proposal

Save as `docs/prompts/phase_14.md`. Paste into the VS Code agent:

> Execute Phase 14 exactly as written in docs/prompts/phase_14.md. Stop at its gate.

---

## Rules

- NumPy for all model code. PyTorch only in tests.
- CPU only, fixed seeds.
- No 2025 or 2026.
- Never edit `docs/DECISIONS.md` or `docs/prompts/`. Never hand-edit `results/`. Never commit with a failing test.

## Part 0 — three fix-ups from Phase 13.5

1. **The PyTorch reference table must be computed, not typed.** The 13.5 runner had the measured differences pasted into it as numbers.
   - Move the comparison code into a function, `src/validation/torch_reference.py::compare_with_torch()`.
   - It builds the models, copies the weights, and returns the maximum differences for hidden state, cell state, output and every gradient.
   - The runner and the tests both call it. Remove every hard-coded difference value from `experiments/run_phase13_5.py`.
   - Regenerate `results/phase13_5_torch_reference.csv` from the function.
2. **The "last lap +0.5 s" sensitivity is wrong for ridge and the MLP.** Both show exactly 0.0000, but the last pre-stop lap feeds several event features:
   - `previous_lap_3`
   - `previous_mean_pace`, `previous_std` and `previous_slope`
   - `stint_loss_s` and `stint_best_clean_lap`, where the lap affects them
   - `out_lap_vs_prev_mean_s`

   Apply the change by recomputing those features with the same formulas used in `build_features.py` (import them, don't re-implement them). Re-run that row of the sensitivity table. Add a test confirming that the perturbation changes `previous_mean_pace` by exactly +0.5/3 s.
3. **Check the rebuilt models are the same models.** Phase 13.5 retrained the chosen models to inspect them. For each model (Huber ridge, MLP, RNN V4 rollout, LSTM V4 rollout, E2 event LSTM), compare its 2024 predictions with the matching column of `results/phase13_predictions_setupB.csv` and report the largest absolute difference.
   - Anything above 1e-9 needs an explanation (seed, data order, or config mismatch) and a fix, so the x-ray explains exactly the models that were scored.

Regenerate the 13.5 outputs affected by these fixes. Record the changes in `docs/PROGRESS.md` under Phase 13.5.

## Part 1 — save trained models (D-007)

Later phases (the 2025 backtest, the 2026 test and the replay app) must load models, not retrain them on the fly.

- Create `src/models/persistence.py` with `save_model(model, preprocessor, config, path)` and `load_model(path)`:
  - weights and preprocessing statistics go to `.npz`
  - the config goes to `config.json`: hyperparameters, feature lists, target reference, seed list, training seasons and races, the git commit, and the date
  - for 5-seed models, save all 5 seeds; loading returns an object whose `.predict` averages them
- Save every candidate below, trained exactly as in Setup B (train on 2023), to `models/setupB/<name>/`.
- Test that every saved model reloads and reproduces its Setup B predictions to 1e-12.
- Add `models/` to `.gitignore`, except for `config.json` files. Weights are rebuilt by script, configs are tracked.

## Part 2 — pre-registered blend test

This is the last fair chance for a sequence model to add value: blending its prediction with Huber ridge's.

- **Blends:**
  - **BL-E2:** `(1 − w) · HuberRidge + w · EventLSTM`
  - **BL-RNN:** `(1 − w) · HuberRidge + w · RNN_V4_rollout`
- **Weights:** w ∈ {0, 0.1, 0.2, 0.3, 0.5}.
- **Choosing w, on 2023 only:**
  1. Train Huber ridge, the event LSTM and RNN V4 on the 2023 races *excluding* the last 5 by date, with each model's existing hyperparameters and seeds.
  2. Predict the rebound events in those 5 held-out races.
  3. Pick the w with the lowest MAE there. If two are within 0.005 s, take the smaller w.
- **Applying it:** apply the chosen w to the full Setup B predictions (models trained on all of 2023) on the 2024 common set.
- **Report for both blends:**
  - every w's validation MAE
  - the chosen w
  - its 2024 MAE with CI
  - paired difference vs Huber ridge and vs B1

## Part 3 — the comparison table

Build one table on the 2024 common set covering:
- B1 and Huber ridge
- the MLP
- E1 event ridge and E2 event LSTM
- RNN V4 rollout and LSTM V4 rollout
- both blends at their chosen w

Columns:
- n, MAE with CI, RMSE, within 0.5 s, mean signed error (bias)
- paired difference vs B1 (mean, CI, share better)
- paired difference vs Huber ridge (mean, CI, share better)

Do it with and without mandated-limit races. Remember that the no-mandated sequence models must be the retrained versions from 13.1 Part 4 where they exist; otherwise say "same as full".

## Part 4 — freeze proposal (not the freeze itself)

Write `configs/frozen_model_proposal.json`, applying this pre-registered rule:

- **Headline model:**
  - The blend with the lower 2023-validation MAE, if its chosen w > 0 **and** that validation MAE beats Huber ridge's by at least 0.01 s.
  - Otherwise Huber ridge.
  - The choice is made only from 2023 validation numbers. Report the 2024 numbers alongside, but they don't decide anything.
- **Reference:** B1.
- **Carried for comparison,** scored in 2025 and 2026 so the write-up can show whether the gaps hold:
  - the MLP
  - the event LSTM (E2)
  - RNN V4 rollout
  - LSTM V4 rollout
- **For each model:**
  - name and role (headline, reference or comparison)
  - hyperparameters, features, target reference and seeds
  - the path to the saved Setup B model and the current commit hash
  - how it will be retrained for the 2025 backtest: train on 2023 + 2024, early stopping on the last 5 races of 2024, with the same hyperparameters and seeds
- **Copy the key lines of `rules` from `configs/split_manifest.json` into the proposal:**
  - 2025 is scored once per frozen version
  - 2026 is scored once, after the student writes "open 2026"

## Outputs

- `results/phase14_blends.csv`, `results/phase14_comparison.csv`
- the regenerated 13.5 files from Part 0
- `models/setupB/*/config.json` (tracked) and weights (untracked)
- `configs/frozen_model_proposal.json`
- `reports/phase14_selection.md`:
  - the Part 0 fixes and their results
  - the blend tables
  - the comparison table
  - how the rule was applied, step by step
  - the proposed frozen set
  - a plain paragraph on what the project has shown so far
- Update `docs/PROGRESS.md`.

## Gate

`pytest -q` must report 0 failed, and `python src/validation/audit.py` must pass 10/10. Commit with this message:

`Phase 14: x-ray fix-ups, saved models, blend test, freeze proposal`

Then stop. **Do not freeze anything, tag anything, or touch 2025.** In the final message, print:
- Part 0 results: whether the torch table is now computed, the new "last lap" sensitivity row, and the prediction-match maxima
- both blend tables, with the chosen w
- the comparison table (with mandated races)
- the proposed frozen set, with the rule's reasoning in two sentences
- the pytest summary line
