# REBOUND Agent Instructions

- Project: Formula 1 machine-learning project predicting post-pit-stop pace change.
- Scope: verified, leak-free datasets and models. D-004: the agent implements and trains all models; the student reviews and approves at each gate.
- Season roles: 2023 is initial training, 2024 is validation, 2025 is the historical backtest (scored once in Phase 16, tag `backtest-2025`), and 2026 is the final holdout (Phase 18).

## Rules that never change

- Every feature must be known at or before its prediction timestamp.
- Use backward, as-of weather joins only.
- Never fit scaling, imputation, or encoding on evaluation rows, including early-stopping holdouts. Fit them only on the training rows of the current experiment, which may span more than one season.
- Never use random lap-level splits.
- Never modify `data/raw/` or `data/holdout/` contents by hand.
- No TensorFlow, PyTorch, or other model framework for the models. PyTorch is allowed only inside the reference test that checks the NumPy RNN and LSTM.
- CPU only.
- Never claim a command worked without real output.
- Do not weaken tests to make them pass.
- Never edit files in `results/` by hand; every result value must be produced by a script.
- Never commit while any test fails.

## 2025 rules

- The committed file `results/phase16_predictions_2025.csv` may be read and analysed after checking its SHA-256 against `results/phase16_predictions_2025.sha256`.
- Never retrain, retune, re-select or reweight any model because of 2025 results.
- 2025 rows may be used for fitting only in the Phase 18 final training (`model-v2`), with the recipe pre-registered in D-019 and tag `prereg-2026`.

## 2026 rules

- The agent never opens, lists, loads or processes any file under `data/holdout/` (2026).
- The agent may write and test code for the 2026 download, pipeline, scoring and metrics, using 2023–2025 data only, once tag `prereg-2026` exists.
- The project owner runs every command that touches 2026: download, pipeline, one-shot scoring and metrics.
- After the owner has committed `results/phase18_predictions_2026.csv` and its `.sha256`, the agent may read that committed file, after checking its hash, to write the reports Phase 18 asks for.
- Never fit, tune or select anything on 2026 rows.

Before any work, read `docs/PROGRESS.md` and the current phase prompt in `docs/prompts/`.
