# Phase 15.1: Fix the freeze before the 2025 backtest

## Where we are

Phase 15 is committed as `69beef4` and tagged `model-v1`. The review found problems with the freeze that have to be fixed before any 2025 data is touched. This phase fixes them, retrains exp2 where needed, and creates a new tag `model-v1.1`.

Hard rules for this phase:

- Do not open, load, list or score any 2025 file (events, targets, features, holdout). The loader guard from Phase 15 stays on.
- Do not change any model's hyperparameters or the nine-model set.
- Do not move or delete the `model-v1` tag. It stays on `69beef4` as a record of what was frozen first.
- If anything below conflicts with `docs/DECISIONS.md`, stop and ask me before changing code.

## Step 0: Report first, change nothing

Print the following before you edit anything:

1. `git diff 4dfa2e2 model-v1 -- src/` in full, so I can see exactly what changed in `src/models/ridge.py` and `src/models/mlp.py`.
2. The exact sentence(s) in `docs/DECISIONS.md` or `docs/PROJECT_CONTEXT.md` you relied on when you called pooled 2023+2024 preprocessing a "cross-season" violation. Quote them with file and line.
3. For each exp2 model that uses early stopping (MLP, E2, RNN V4, LSTM V4): which rows were used as the early-stopping set, and the stopping epoch for each seed.
4. For BL-E2 and BL-RNN in exp2: the paths of the component weights they load. Confirm they use the exp2 Huber/E2/RNN weights and not the Setup B ones.
5. Setup B reproducibility after the `src/` change: retrain Setup B Huber ridge and MLP (seed 0) with the current code and report the max absolute difference against `results/phase13_predictions_setupB.csv`.

Then continue to Step 1 unless item 2 shows a rule that really does forbid pooling the two training seasons. In that case stop and ask.

## Step 1: Preprocessing fits on the training rows, whatever seasons they cover

The project rule is about evaluation leakage: preprocessing statistics are never fit on rows the model will be evaluated on. In exp2 the training set is 2023 + 2024 and the evaluation set is 2025, so the scaler and any other fitted transforms must be fit on all 2023 + 2024 training rows. Fitting on 2023 alone isn't stricter. It just scales half the training data with stats from another season, and it doesn't match B1, which already uses the pooled median.

- Make each preprocessor fit on exactly the rows passed in as training data. No season-specific special case in `src/models/`.
- If the Phase 15 edit added a season argument or similar, remove it and keep the code generic.
- Setup B must be unchanged: rerun the check from Step 0 item 5 and require max abs diff < 1e-9. Add a test that locks this in.

## Step 2: Early stopping must not use training rows

Based on Step 0 item 3:

- If the early-stopping set is a race-grouped split held out from 2023 + 2024 (no race appears in both fit and stop sets), keep it and record the split in each config.
- If it is all of 2024, all training rows, or anything that overlaps the fitted rows, switch to a fixed epoch count per model: the median best epoch across the Setup B seeds for that model, recorded in the config as `fixed_epochs` with a note on where it came from.

## Step 3: Retrain exp2 and commit the weights

- Retrain all nine exp2 models with Steps 1 and 2 applied. Keep the 2023/2024-only loader guard.
- Commit the weight archives this time (`git add -f models/exp2/*/weights.npz`). Report the total size first. If it is over 50 MB, stop and ask.
- Write `models/exp2/MANIFEST.json` with, for each model: name, role, SHA-256 of `weights.npz`, SHA-256 of `config.json`, training seasons, preprocessing fit rows, early-stopping method, training time.
- Add a test that recomputes the hashes and fails if any file differs from the manifest. This is what proves later that the 2025 backtest used the frozen weights.

## Step 4: Fix the 2024 error report

- In the "highest-MAE groups" section, only rank groups with n ≥ 20. List smaller groups (Monaco n=6, Qatar n=2, pit-window yellow n=12, etc.) under a separate heading, "Too few stops to rank", with their numbers.
- Add a data check, report only, no filtering: list every 2024 stop where the out-lap was faster than the mean of the prior stint (the Monaco BOT and SAR rows in the top-10 errors show -1.4 s and -1.6 s). For each, show the prior stint's lap times and any SC/VSC/yellow flags. A negative out-lap delta is physically odd and may mean the prior stint was traffic-bound or deliberately slow, which would distort the target. I'll decide what to do with these after reading the list.
- Note in the report that Huber ridge loses to both B1 and E2 on the pit-window-yellow group (0.688 vs 0.643 / 0.615), with the caveat that n=12.

## Step 5: Decision log

Append to `docs/DECISIONS.md`, matching the existing entry format:

**D-009: Exp2 preprocessing and early stopping.** Preprocessing statistics are fit on all exp2 training rows (2023 + 2024), never on 2025. Phase 15 first fit them on 2023 only, reading "no cross-season preprocessing" as forbidding pooled training seasons. That rule exists to stop evaluation leakage, and pooling two training seasons doesn't leak anything. Alternative rejected: 2023-only fit, because it scales 2024 training rows with another season's statistics and is inconsistent with B1's pooled median. Early stopping: [fill in whichever Step 2 branch applied, and why]. `model-v1` is kept as a historical tag; `model-v1.1` is the freeze used for the 2025 backtest.

**D-010: Nine-model frozen set.** The Phase 15 prompt said ten models but listed nine. The prompt's count was wrong; the frozen set is the nine listed models. No model was added to fill the count.

## Step 6: Gate, commit, tag

- `pytest -q` (all pass) and `python src/validation/audit.py` (10/10).
- Stage files by name. Do not use `git add -A`.
- Commit: `Phase 15.1: pooled exp2 preprocessing, early-stopping fix, committed weights with hash manifest`
- Tag the commit `model-v1.1`. Leave `model-v1` where it is.
- Final report: Step 0 findings, what changed, new exp2 training times, total weight size, test count, audit result, commit hash, and the out-lap list from Step 4.
