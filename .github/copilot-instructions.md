# REBOUND Agent Instructions

- Project: Formula 1 machine-learning data engineering for post-pit-stop pace prediction.
- Scope: build verified, leak-free datasets; the student writes every model in NumPy.
- Season roles: 2023 is initial training, 2024 is validation, 2025 is historical backtesting, and 2026 is untouched final holdout.

## Rules that never change

- Never read, load, process, or use `data/holdout/` (`2026`).
- Never report or inspect 2025 target statistics; generate 2025 files structurally only.
- Never modify `data/raw/`.
- Every feature must be known at or before its prediction timestamp.
- Use backward, as-of weather joins only.
- Never fit scaling, imputation, or encoding across seasons.
- Never use random lap-level splits.
- No TensorFlow, PyTorch, or other model framework.
- CPU only.
- Never claim a command worked without real output.
- Do not weaken tests to make them pass.


## Model work (D-004)
From Phase 09 the agent implements and trains all models: baselines, ridge regression, MLP, RNN, LSTM, rollout evaluation, and the replay app. The student reviews and approves at every gate. Models use NumPy and pandas only, CPU only, with fixed seeds. All data-integrity rules below still apply in full.

## Responsibility boundary

- Assistant scope is ingestion, normalization, cleaning, event extraction, feature/target engineering, and tests.
- Student scope is every baseline and model implementation, training, and tuning.
- Do not implement, train, or tune models, and do not compute baseline scores.

Before any work, read `docs/PROGRESS.md` and the current phase prompt in `docs/prompts/`.
