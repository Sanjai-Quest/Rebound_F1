# REBOUND — Phase 13.5: Model X-Ray (from-scratch RNN and LSTM, shown from the inside)

Save as `docs/prompts/phase_13_5.md`. Run it **after Phase 13 is committed**. Paste into the VS Code agent:

> Execute Phase 13.5 exactly as written in docs/prompts/phase_13_5.md. Stop at its gate.

---

## Goal

Show, on real 2024 pit stops, three things:
1. that the hand-written NumPy RNN and LSTM compute exactly what an industry library computes
2. how each model's prediction differs for the same stop
3. what happens *inside* the RNN and LSTM as they read the five laps before the stop

No model is retrained or re-selected here. This phase only explains the models Phase 13 already trained.

## Rules

- All model code stays NumPy. PyTorch is allowed **only** in tests, as a reference to check against (D-006).
- 2024 only (the validation season). No 2025 or 2026.
- Never edit `docs/DECISIONS.md` or `docs/prompts/`.
- Fixed seeds. Every figure has a title, labelled axes with units, and the event_id in the title.

## Part 1 — prove the from-scratch models match PyTorch (D-006)

- Add `torch` (CPU build) to a new `requirements-dev.txt`, not to `requirements.txt`. If it can't be installed, mark the tests as skipped with a clear reason and say so in the report. Don't fake a pass.
- `tests/test_torch_reference.py`, everything in float64:
  1. **RNN:** build `torch.nn.RNN(input, H, nonlinearity="tanh", batch_first=True)` and copy the NumPy weights into it.
     - `W_x` → `weight_ih_l0`, `W_h` → `weight_hh_l0`
     - put the NumPy bias in `bias_ih_l0`, and set `bias_hh_l0` to zero
     - add the same linear head on [h₅ ; ctx]
     - On a random batch, the final hidden states and the outputs must match the NumPy model to 1e-10.
  2. **LSTM:** the same with `torch.nn.LSTM`. Map the gate blocks to PyTorch's order (**input, forget, cell, output**), and document the mapping in the test. Hidden state, cell state and output must match to 1e-10.
  3. **Gradients:** run the same Huber loss in PyTorch, call `.backward()`, and compare every gradient with the NumPy BPTT gradients. Must match to 1e-8.
- Report the largest absolute difference for each comparison in a table.

Why this matters: "my LSTM matches PyTorch's LSTM to ten decimal places, forward and backward" is the strongest evidence possible that the from-scratch code is right.

## Part 2 — pick the showcase stops

From the 2024 common set, choose 6 events by a fixed rule (no hand-picking):
1. the largest actual gain (most negative `target_pace_delta`)
2. the smallest actual gain (most positive target)
3. the event closest to the median target
4. the most common transition (likely MEDIUM→HARD): the event closest to that group's median
5. a stop onto SOFT, the one closest to that group's median
6. the event where Huber ridge and the LSTM disagree most

Save the list with the reason for each choice to `results/phase13_5_showcase_events.csv`.

## Part 3 — the same stop, every model

For each showcase event, one figure, `reports/figures/xray_<event_id>_laps.png`:
- the actual lap times: 3 laps before the stop, then the 2 laps after the out-lap
- the predicted lap 1 and lap 2 from the RNN rollout and the LSTM rollout
- horizontal lines for the predicted event change from B1, Huber ridge and the MLP, drawn as predicted post-stop pace = mean of the last 3 laps + prediction

And a table in the report with: actual target, each model's prediction, and each model's error.

## Part 4 — inside each model

**Ridge (why it predicted this):** for each showcase event, the top 6 feature contributions, meaning coefficient × standardised feature value, plus the intercept. They must sum to the prediction; add a test that checks it. Show these as a bar chart (`xray_<event_id>_ridge.png`).

**RNN:** a heatmap of the hidden state, units × 5 steps, for the chosen configuration's seed 0 (`xray_<event_id>_rnn_hidden.png`). Underneath it, a line of the lap time at each step, so you can see the state change as the laps change.

**LSTM:** for each of the 5 steps, the mean **input**, **forget** and **output** gate activations, plus the cell-state norm (`xray_<event_id>_lstm_gates.png`). Also one heatmap of the forget gate, units × steps. Explain in one sentence per event what the gates suggest. For example: "the forget gate stays near 1 for most units, so the memory carries through all five laps".

## Part 5 — how the models respond to change (sensitivity)

For **all** 2024 common-set events, change one input at a time and record the average change in each model's prediction:
1. old tyre age +5 laps and +10 laps
2. new compound switched to SOFT, then to HARD (where valid)
3. the last history lap made 0.5 s slower (sequence models and ridge only)
4. track temperature +5 °C

Models: Huber ridge, MLP, RNN rollout, LSTM rollout.

- Plot one panel per perturbation, with the models side by side (`xray_sensitivity.png`).
- Also draw a partial-dependence line: old tyre age from 5 to 35 laps on the x-axis, average predicted change on the y-axis, one line per model (`xray_tyre_age_dependence.png`). Ridge must come out as a straight line; that doubles as a sanity check.

Change tyre age consistently in both the event features and the sequence inputs: shift the `tyre_age_laps` of every history step by the same amount.

## Part 6 — outputs

- `results/phase13_5_showcase_events.csv`, `results/phase13_5_sensitivity.csv`, `results/phase13_5_torch_reference.csv`
- all the figures above
- `notebooks/05_model_xray.ipynb`: loads the saved results and figures and explains each one for a beginner, in plain words. Execute it and save the outputs.
- `reports/phase13_5_xray.md`, with:
  - the PyTorch match table
  - the showcase table
  - one paragraph per showcase event
  - the sensitivity findings
  - a short plain conclusion on how a linear model, a small network and the two recurrent models behave differently on the same stops
- Update `docs/PROGRESS.md`.

## Gate

Run the full pytest suite and `python src/validation/audit.py`. Commit with this message:

`Phase 13.5: PyTorch reference checks, model x-ray, sensitivity`

Then stop. In the final message, print:
- the PyTorch match table
- the showcase table (actual vs each model)
- the sensitivity table
- the list of figures created
