# REBOUND — Phase 13: Diagnose the Rollout, LSTM, Event-Level Sequence Check

Save as `docs/prompts/phase_13.md`. Paste into the VS Code agent:

> Execute Phase 13 exactly as written in docs/prompts/phase_13.md. Stop at its gate.

---

## Rules

Same as Phase 12:
- NumPy and pandas only, CPU only, fixed seeds.
- Data through the loaders, splits from the manifest.
- Every learned statistic is fitted on training data only.
- No 2025 or 2026.
- Never edit `docs/DECISIONS.md` or anything in `docs/prompts/`.

## Why this phase looks like this

Phase 12's RNN rollout scored **0.783 s** on 2024. That's worse than always guessing the median (0.639 s) and much worse than Huber ridge (0.518 s). At the first lap after a stop (jump position 5), the simple group median L1 (0.748 s) beat both lap ridge and the RNN.

Before building an LSTM that might fail the same way, find out why. Phase 13 has four parts:
1. Diagnostics on the existing rollouts.
2. A **pre-registered**, fixed set of design variants for the RNN, chosen on 2023 data only.
3. The LSTM, trained with the default design and the chosen variant.
4. An event-level sequence check: does the pre-stop lap sequence help when trained directly on events?

**Selection rule for this whole phase:** choose between variants using **2023 validation events**, meaning the rebound events in the last 5 races of 2023 by date. Those races are already held out of lap-model training. Report every variant's 2024 numbers, not just the winner's. 2024 never decides anything here.

## Part 0 — diagnostics on Phase 12 models (no retraining)

For the L1, lap-ridge and RNN rollouts on the 2024 common set, report:
1. **Bias:** mean signed error (prediction − actual) of the event prediction. Positive means the model predicts too small a gain.
2. **Step errors:**
   - MAE of predicted lap 1 vs `future_lap_1`
   - MAE of predicted lap 2 vs `future_lap_2`
   - mean signed error for each
3. **Teacher-forced step 2 (diagnostic only):** re-run step 2 using the *actual* lap 1 time instead of the predicted one, and report the event MAE. Label it clearly as **not a valid prediction**. It only shows how much error step 1 passes on to step 2.
4. **Training share of rebound windows:** how many 2023 training windows have jump position 5, as a count and a percentage.
5. **The L1 rollout's event MAE and paired difference vs B1.** This was missing from the Phase 12 summary.

Write a short paragraph naming the most likely cause, from these numbers.

## Part 1 — pre-registered RNN variants

Use the RNN configuration Phase 12 chose (same H and weight decay). Train these five variants, 5 seeds each, with early stopping on lap-level validation MAE as before:

| Variant | Loss | Window weights | Target reference |
|---|---|---|---|
| V0 | Huber δ = 0.5 | none | last history lap (Phase 12 setup) |
| V1 | MSE | none | last history lap |
| V2 | Huber δ = 0.5 | jump position 5 windows × 10 | last history lap |
| V3 | Huber δ = 0.5 | none | mean of last 3 history laps |
| V4 | MSE | jump position 5 windows × 10 | mean of last 3 history laps |

**Why each one:**
- **V1:** Huber with δ = 0.5 treats the large lap-time drops after a stop (often −1 to −3 s) as outliers and shrinks their influence.
- **V2:** rebound windows are a small share of training, so the model may simply be ignoring them.
- **V3:** a single last lap is a noisy reference; the event target itself uses a 3-lap mean.

**Target reference for V3 and V4:**
- `y = target lap time − mean(last 3 history lap times)`.
- Rollout:
  - lap 1 = mean of the last 3 history laps + Δ₁
  - for step 2, the reference is the mean of the last 3 laps in the shifted history (two real laps plus predicted lap 1), and lap 2 = that mean + Δ₂
- Update `rollout()` to accept a `reference` argument ("last" or "mean3").
- Extend the oracle test to both references. It must reproduce the target exactly.

**Weighted loss:** multiply each window's loss and gradient by its weight, then normalise by the weight sum in the batch. Add a gradient check for weighted Huber and weighted MSE.

**Selection:** for each variant, roll out on the **2023 validation events** (the rebound events in the 5 held-out 2023 races, from the 2023 rollout set) and compute event MAE. Choose the variant with the lowest validation-event MAE. If two are within 0.01 s, choose the simpler one, in the order V0 < V1 < V3 < V2 < V4.

**Report for every variant:**
- validation-event MAE
- 2024 event MAE with CI
- paired difference vs B1 and vs Huber ridge on 2024
- bias
- lap-level position-5 MAE on 2024

## Part 2 — LSTM (`src/models/lstm.py`)

- Standard LSTM cell with input, forget, cell and output gates:
  - Xavier initialisation for input weights
  - orthogonal for recurrent weights
  - forget-gate bias initialised to 1.0
- Same head as the RNN: a linear output on [h₅ ; ctx], with the output bias at the training median of the target.
- Backprop through time written by hand, with gradient-norm clipping at 5.0.
- Gradient check with the Phase 11 helper on every parameter tensor (batch 3, 5 steps, 4 inputs, hidden 3, 2 context features), relative error < 1e-6. Plus a broken-gradient test.
- Train two designs:
  - the **V0** design
  - the **chosen Part 1 variant** (skip this if V0 was chosen)
- Grid for each: H ∈ {16, 32} × weight decay ∈ {1e-4, 1e-3}, 5 seeds.
- Pick the configuration by 2023 validation-event rollout MAE.
- Report the same columns as Part 1, plus lap-level overall and position-5 MAE on 2024.

## Part 3 — event-level sequence check (the D-001 comparison)

Train directly on pit-stop events, using the rollout arrays from the 2023 rollout set (the common evaluation events only).

- **E1, event sequence ridge:**
  - flatten the preprocessed `X_hist`, then append `X_ctx_step1` and `X_ctx_step2`
  - closed-form ridge predicting `target_pace_delta`
  - λ from {1, 10, 100, 1000} by leave-one-race-out inside 2023
- **E2, event LSTM:**
  - an LSTM over `X_hist`, then a head on [h₅ ; ctx1 ; ctx2] predicting `target_pace_delta`
  - H ∈ {8, 16}, weight decay ∈ {1e-3, 1e-2}, 5 seeds
  - early stopping on the last 5 races of 2023
  - configuration chosen by validation MAE
- Evaluate both on the 2024 common set, with paired differences vs B1 and vs Huber ridge.

The question: does the pre-stop sequence add anything over Huber ridge's hand-made features when trained on events directly?

## Part 4 — the no-mandated setting for sequence models

Phase 12 printed identical numbers for both settings, because 2024 has no mandated race and the lap models were trained on all 2023 windows either way. For the **final chosen** lap-level model only (the best of Parts 1 and 2 by validation-event MAE), retrain it without the 2023 Qatar windows and events, and report its 2024 numbers. Say plainly in the report that this is the only meaningful no-mandated check for sequence models on 2024.

## Part 5 — outputs

- `results/phase13_diagnostics.csv` (Part 0)
- `results/phase13_rnn_variants.csv` (Part 1)
- `results/phase13_lstm.csv` (Part 2)
- `results/phase13_event_sequence.csv` (Part 3)
- `results/phase13_predictions_setupB.csv`: the Phase 12 predictions plus one column per new model. Earlier columns must be unchanged (tolerance 1e-12).
- `reports/figures/phase13_lstm_training_curves.png`
- `reports/phase13_lstm.md`:
  - the diagnostics paragraph
  - the variant table with the selection reasoning
  - the LSTM table
  - the event-sequence table
  - a final ranking of every model so far on the 2024 common set (MAE, CI, paired vs Huber ridge)
  - a plain conclusion: is any sequence model now competitive with Huber ridge, and what explains the result?
- Update `docs/PROGRESS.md`.

**Runtime budget:** 25 minutes total. If Part 1 would exceed it, screen the variants with 3 seeds instead of 5, then retrain only the chosen variant with 5 seeds, and say so.

## Gate

Run the full pytest suite and `python src/validation/audit.py`. Commit with this message:

`Phase 13: rollout diagnostics, RNN variants, LSTM, event-level sequence check`

Then stop. In the final message, print:
- the Part 0 diagnostics (bias, step-1 and step-2 MAE, teacher-forced MAE, rebound-window share, L1 rollout)
- the variant table (validation-event MAE and 2024 MAE with paired vs Huber ridge) and which variant was chosen
- the LSTM and event-sequence results
- the final 2024 ranking table
- the LSTM gradient-check maxima
- runtimes
