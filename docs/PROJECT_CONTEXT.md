# REBOUND â€” Project Context, Requirements, and Restrictions

## 1. Project Overview

**Project Name:** REBOUND: Formula 1 Post-Pit-Stop Pace Prediction  
**Objective:** Predict the change in a driver's average race pace following a tyre replacement using historical lap performance, tyre information, and environmental conditions.

## 2. Prediction Definition & Temporal Boundary

- **Target Variable:** Change in average pace comparing:
  - **Post-pit window:** First **2 complete racing laps** immediately *after* the out-lap.
  - **Pre-pit baseline:** Last **3 complete racing laps** immediately *before* the pit-in lap.
- **Prediction Timestamp:** End of the **out-lap**.
- **Anti-Leakage Rule:** Every feature computed for a pit-stop sample must depend only on information observable at or before the end of that pit stop's out-lap. Pit-in lap, pit-stop duration, out-lap telemetry/times, pre-pit racing laps, tyre compound choices, and pre/at-out-lap weather are valid; laps occurring after the out-lap must only be used to compute the ground-truth target (and never as inputs).

## 3. Dataset Split & Evaluation Strategy

| Partition | Season(s) | Purpose |
| :--- | :--- | :--- |
| Initial Training | `2023` | Exploratory data analysis, pipeline design, initial training datasets |
| Validation | `2024` | Feature validation and hyperparameter/architecture selection (by student) |
| Historical Backtesting | `2025` | Out-of-time historical backtesting prior to final fit |
| Final Training | `2023â€“2025` | Combined training set after model selection is frozen |
| Final Evaluation (Holdout) | `2026` | Completely unseen final evaluation |

- **2026 Holdout Isolation:** The `2026` season data stored under `data/holdout/2026/` must **never** be used during development, exploratory analysis, schema tuning, or feature selection.

## 4. Division of Responsibilities

- **Assistant / Data Engineering Scope:** Environment setup, data ingestion, integrity validation, cleaning, pit-stop window extraction, feature/target dataset engineering, manifest generation, and automated tests.
- **Modeling Scope (D-004):** From Phase 09 the agent implements and trains all models (baselines, ridge, MLP, RNN, LSTM, rollout) in NumPy; the student reviews and approves at each gate.

## 5. Global Restrictions (Apply to All Phases)

1. **CPU-based development only.**
2. **No TensorFlow or PyTorch** (or deep learning frameworks).
3. **Models only from Phase 09 onwards (D-004)**, NumPy and pandas only, CPU only, following every data-integrity rule.
4. **No frontend, REST API, or microservices.**
5. **No fabricated datasets or results** â€” all outputs must derive from genuine race data and verified runs.
6. **Never modify original raw data** â€” `data/raw/` and `data/holdout/` are strictly read-only inputs.
7. **Never use 2026 for development or feature selection.**
8. **Keep implementation beginner-friendly** â€” clear structure, readable Python, minimal magic.
9. **Document all assumptions and decisions** â€” keep `docs/` updated whenever a design choice is made.
10. **Use meaningful function names and concise explanations** â€” write self-explanatory code with focused docstrings and comments explaining *why*.

## 6. Environment & Tooling Baseline

- **OS / IDE:** Windows + VS Code
- **Python Environment:** Local `.venv` virtual environment
- **Core Libraries:** `numpy`, `pandas`, `matplotlib`, `requests`, `jupyter`, `ipykernel`, `pytest`
- **Version Control:** Git repository excluding `.venv/`, caches, raw/holdout/generated data, and credentials.

## 7. Design decisions

> D-001 (2026-12-12): The recurrent models (RNN/LSTM) will be trained on lap-level stint sequences (every clean racing lap, predicting the next lap), not only on the ~800 pit-stop events. The REBOUND pit-stop events remain the headline evaluation target: the sequence model's prediction for the two laps after the out-lap is scored against `target_pace_delta`. Reason: a 2023 probe showed a constant baseline reaches ~0.585 s leave-one-race-out MAE on 380 events, and the pre-pit 3-lap shape adds almost nothing, so an event-only LSTM has too little data and too little sequential signal.

> D-002 (2026-12-13): Yellow flags on the pit-in or out-lap do not reject an event, because those laps are not part of the target calculation. Pre-pit and target-window laps must be fully green.

> D-003 (2026-12-13): Sequence windows may jump one verified pit stop in any position; history features are as-of the end of the last history lap, target context as-of the start of the target lap.

D-004 (2026-12-13): From Phase 09 the agent implements and trains models under the same data rules. The student reviews and approves at each gate. This replaces the earlier "student writes all models" restriction.

D-005: Circuit prior is not used across races with mandated stint limits, because forced-stint races are not comparable to normal ones.

> D-008 (2026-12-14): The student overrides the Phase 14 headline rule before any 2025 data is touched. Headline model = **Huber ridge**, not BL-RNN. Reason: the rule picked BL-RNN on 2023's last 5 races (~80 stops, w = 0.5 at the edge of the grid), but on the 2024 validation season (441 stops), the season the split manifest reserves for model selection, BL-RNN is worse than Huber ridge by +0.045 s [+0.017, +0.075]. Both blends remain in the frozen set as comparisons and are scored on 2025.
