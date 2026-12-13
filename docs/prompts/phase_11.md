# REBOUND — Phase 11: Training Utilities, Gradient Checks, MLP

Save as `docs/prompts/phase_11.md`. Paste into the VS Code agent:

> Execute Phase 11 exactly as written in docs/prompts/phase_11.md. Stop at its gate.

---

## Rules

Same as Phase 10:
- NumPy and pandas only, CPU only, fixed seeds.
- Data through the loaders, splits from the manifest.
- Every learned statistic is fitted on training data only.
- No 2025 or 2026.

## Part 0 — explain the 2024 no-Qatar count change (before anything else)

In Phase 08, `common_eval_events_2024_no_qatar.csv` had 441 events, the same as the full 2024 set. That was intentional: no 2024 race had a mandated stint limit. In Phase 10 the no-Qatar 2024 rows show **n = 439**.

1. Find out what changed that file, and when. Show the git diff of `data/manifests/common_eval_events_2024_no_qatar.csv` (or of the code that builds it) between `c607526` and `bdeccfb`, and list the 2 removed event_ids.
2. The documented definition (Phase 08) is: **exclude races with a non-null `mandated_stint_limit_laps`**. The race name doesn't matter. If the file now excludes 2024 Qatar by name, restore the documented rule, regenerate the manifests, and re-run only the no-Qatar rows of Phase 09 and Phase 10. Report the old and new numbers for those rows.
3. Add a test that the no-Qatar manifests are built from `race_flags.json`, not from race names: a 2024 Qatar event must stay in the 2024 no-Qatar set.

Record what you found in `docs/PROGRESS.md` under Phase 10.

## Part 1 — training utilities (`src/models/train_utils.py`)

- `Adam` optimiser: β1 = 0.9, β2 = 0.999, ε = 1e-8, with bias correction. L2 weight decay applied to weights only, not biases.
- `huber_loss(y, p, delta)`, returning the loss and its gradient with respect to `p`.
- A mini-batch iterator with a seeded shuffle.
- Early stopping: track validation MAE every epoch, keep the best weights, stop after `patience` epochs without improvement.
- `validation_races(train_races, season, k=5)`: the last k races of the training season in **calendar order**, taken from race dates in the canonical data. Never a random choice.
- float64 everywhere.

Tests:
- Adam on a 1-D quadratic converges to the minimum
- the Huber gradient matches finite differences
- early stopping restores the best weights, not the last ones
- `validation_races` returns the chronologically last races

## Part 2 — gradient checks (`tests/test_gradients.py`)

A reusable helper, `check_gradients(model, X, y, eps=1e-6)`:
- for every parameter tensor, compare the analytic gradient with central finite differences on the full loss (Huber plus weight decay)
- relative error = |a − n| / max(1e-12, |a| + |n|)
- must be < 1e-6 for every element

Apply it to the MLP in this phase, using a tiny random input (batch 4, 5 features, hidden 3). Later phases reuse the helper for the RNN and LSTM.

Also add a "gradient check catches a bug" test: deliberately break one gradient line in a copy of the model and assert the check fails.

## Part 3 — MLP (`src/models/mlp.py`)

**Architecture:** input → dense (H units) → ReLU → dense (1).
- He initialisation for the hidden layer, small initialisation for the output layer.
- Initialise the output bias to the training median of the target, so training starts from baseline B1.

**Preprocessing:** reuse the Phase 10 ridge preprocessor exactly (median imputation, missing indicators, constant-column drop, standardisation, all fitted per training fold). Same feature list as ridge.

**Training:**
- loss: Huber, δ = 0.5 s, on the target in seconds
- Adam, learning rate 1e-3, batch 32, at most 300 epochs
- early stopping with patience 20 on the validation races
- after early stopping, keep the best-epoch weights; don't refit on train + validation

**Hyperparameter grid:** H ∈ {16, 32} × weight decay ∈ {1e-4, 1e-3, 1e-2}, which is 6 configurations.

**Seeds:** 5 seeds (0–4) per configuration. The model's prediction is the **average of the 5 seeds' predictions**. Also report the MAE of each seed on its own, as mean ± std.

## Part 4 — experiments (`experiments/run_phase11.py`)

**Setup B (2023 → 2024):**
- Training races: all 2023 common-set races, minus the last 5 by date, which become validation.
- Pick the configuration with the lowest validation MAE (5-seed average). Refit nothing. Evaluate that configuration's 5-seed average on the 2024 common set.
- Report every configuration's validation MAE, so the choice is visible.

**Setup A (2023 leave-one-race-out, nested):**
- For each held-out race, the remaining 21 races split into training and validation (the last 5 of those 21 by date).
- Choose the configuration by validation MAE inside that fold, then predict the held-out race with that configuration's 5-seed average.

**Runtime:** if Setup A would take more than 15 minutes, cut the grid to H = 16 with weight decay ∈ {1e-3, 1e-2}, and say so in the report. Report the actual runtime per setup.

**Both setups, with and without mandated-limit races.**

**Comparisons** (paired race-level bootstrap, 2000 resamples):
- MLP vs B1
- MLP vs Huber ridge
- MLP vs plain ridge

The MLP only counts as better than ridge if its paired difference against Huber ridge sits entirely below zero.

## Part 5 — outputs

- `results/phase11_setupA.csv` and `results/phase11_setupB.csv`: rows for B1, ridge, Huber ridge and MLP, with and without mandated-limit races. Columns:
  - n, MAE, MAE CI, RMSE, within 0.5 s
  - per-seed MAE mean ± std
  - paired differences vs B1 and vs Huber ridge (mean, CI, share better)
- `results/phase11_config_search.csv`: every configuration's validation MAE, per setup and fold.
- `results/phase11_predictions_setupB.csv`: the Phase 10 predictions plus an `mlp` column, keyed by event_id. Check that the earlier columns are unchanged.
- `reports/figures/phase11_training_curves.png`: training and validation Huber loss per epoch for the chosen Setup B configuration, all 5 seeds.
- `reports/phase11_mlp.md`, containing:
  - the Part 0 findings
  - the chosen configuration and why
  - both result tables
  - the training curves
  - a plain conclusion: does the MLP beat Huber ridge, beat only B1, or neither?
- Update `docs/PROGRESS.md`.

## Gate

Run the full pytest suite (including the gradient checks) and `python src/validation/audit.py`. Commit with this message:

`Phase 11: training utilities, gradient checks, MLP`

Then stop. In the final message, print:
- the Part 0 findings (removed event_ids, and the fix if one was needed)
- the Setup B and Setup A tables (MAE with CI; paired differences vs B1 and vs Huber ridge; both mandated-limit settings)
- the chosen MLP configuration
- the gradient-check results: the largest relative error per parameter tensor
- the runtimes
