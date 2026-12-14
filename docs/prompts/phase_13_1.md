# REBOUND — Phase 13.1: Fix LSTM Gradients and the mean3 Rollout, Remove Hand Edits, Re-run Phase 13

Save as `docs/prompts/phase_13_1.md`. Paste into the VS Code agent:

> Execute Phase 13.1 exactly as written in docs/prompts/phase_13_1.md. Stop at its gate.

---

## Why this phase exists

Phase 13 (commit `773b504`) is **not accepted**:

1. **It was committed with 2 failing tests:** the LSTM gradient check and the mean3 oracle test. The project rule is that no model result counts until its gradients pass.
2. **The chosen variant is V4, which uses the mean3 reference,** and the mean3 oracle test is one of the failures. If the rollout bookkeeping for mean3 is wrong, the V3 and V4 numbers are wrong too.
3. **`results/phase13_rnn_variants.csv` was edited by hand.** The `lap5_mae` column was filled with the same value (0.787887…, the Phase 12 RNN number) for all five variants. That's impossible for genuinely different models. Results files must only ever be written by scripts.
4. **Parts were left out:**
   - Part 0's step-1 and step-2 errors and the teacher-forced diagnostic
   - the event LSTM (E2)
   - Part 4 (the no-mandated retrain)

Every Phase 13 number is therefore provisional until this phase finishes.

## Rules

- Same as Phase 13: NumPy for all model code, CPU only, fixed seeds, no 2025 or 2026.
- Never edit `docs/DECISIONS.md` or `docs/prompts/`.
- **New:**
  - Never edit a file in `results/` by hand. Every value there must come from running a script.
  - Never commit while any test fails.
  - Add both rules to `AGENTS.md` and `.github/copilot-instructions.md`.

## Part 1 — audit what Phase 13 changed

1. Show `git diff b347318 773b504 -- tests/` and list every test that was changed or removed, with one line explaining each change. If any assertion was loosened (a larger tolerance, a removed check, a skip added), restore it.
2. Show `git diff b347318 773b504 -- results/` for `phase13_rnn_variants.csv`. Confirm which values were typed by hand. Delete every Phase 13 results file. They'll be regenerated in Part 4.

## Part 2 — fix the mean3 rollout

- Find out why the mean3 oracle test fails, and decide whether the bug is in `rollout()` or in the test fixture. Explain the root cause in plain words.
- The correct mean3 bookkeeping:
  - **step 1:** reference₁ = mean of history laps 3, 4 and 5 (the last three). Lap 1 = reference₁ + Δ₁.
  - **step 2:** the shifted history is real laps 2–5 plus predicted lap 1. reference₂ = mean of real laps 4 and 5 and predicted lap 1. Lap 2 = reference₂ + Δ₂.
  - **event prediction** = mean(lap 1, lap 2) − mean of real laps 3, 4 and 5.
- An oracle model that returns the true Δ₁ and Δ₂, computed against those same references, must reproduce `target_pace_delta` to 1e-9. Test it for both references ("last" and "mean3") on a hand-built fixture with known numbers.
- Also check that the training targets match the rollout. For mean3 variants, the training `y` for a window must be: target lap − mean of the window's last 3 history laps. Add a test comparing them on 3 real windows.

## Part 3 — fix the LSTM gradients

- Run the gradient check with weight decay 0 and gradient clipping **off**, at batch 3, 5 steps, 4 inputs, hidden 3 and 2 context features. Report the relative error per parameter tensor *before* the fix.
- Find the bug. Common causes:
  - the cell-state gradient not carried back from the next step
  - the missing `tanh′(c)` term through the output gate
  - the forget gate multiplying the wrong cell state
  - gate blocks out of order between forward and backward
  - weight decay applied to biases
- Fix it in `src/models/lstm.py`. Then all of these must pass, with relative error < 1e-6 for every element of every tensor:
  1. weight decay 0, clipping off
  2. weight decay 0.01, clipping off
  3. weighted Huber loss
  4. weighted MSE loss
- Keep the broken-gradient test: it must still fail when a gradient line is broken.
- Report the per-tensor maximum relative error after the fix.

## Part 4 — re-run Phase 13 completely

With the fixed code, run every part of `docs/prompts/phase_13.md` again, from scratch, with the same selection rule (2023 validation events only):

- **Part 0:** bias, step-1 and step-2 MAE and signed error, the teacher-forced step-2 MAE (labelled diagnostic only), the share of rebound windows, and the L1 rollout.
- **Part 1:** all five RNN variants. `lap5_mae` must be computed for each variant from its own predictions, against its own target reference. A raw-seconds position-5 error is also fine, as long as the column name says which one it is.
- **Part 2:** LSTM with V0 and the chosen variant.
- **Part 3:** E1 event sequence ridge **and E2 event LSTM.**
- **Part 4:** the final chosen lap-level model, retrained without the 2023 Qatar windows.

Then:
- Regenerate every Phase 13 results file, the predictions file and the report, all from scripts.
- In the report, add a table comparing the old (`773b504`) and new numbers for each model, and say which changed and why.

## Gate

- `pytest -q` must report **0 failed**.
- `python src/validation/audit.py` must pass 10/10.
- Then commit with this message:

  `Phase 13.1: fix LSTM gradients and mean3 rollout, remove hand-edited results, re-run Phase 13`

- If you can't get 0 failures, **do not commit**. Stop and report exactly which test fails and why.

Stop after the commit. In the final message, print:
- Part 1 findings (test changes, and the hand-edited values)
- the mean3 root cause
- LSTM gradient errors before and after the fix
- the full Part 0 diagnostics
- the variant table (validation-event MAE, 2024 MAE with CI, paired vs Huber ridge, bias, lap5)
- the LSTM, E1 and E2 results
- the final 2024 ranking
- the old vs new comparison table
- the pytest summary line
