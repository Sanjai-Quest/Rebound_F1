# Phase 18: Final training on 2023–2025 and the 2026 final test

## Where we are

The project plan in `docs/PROJECT_CONTEXT.md` has five stages. Stages 1–3 are done: train on 2023, select on 2024, backtest on 2025 (Huber ridge 0.522 vs B1 0.664 s/lap, tag `backtest-2025`). This phase does the last two: **final training on 2023 + 2024 + 2025** and the **one-shot final test on 2026**.

The structure is the same as Phase 16: everything about how the models are trained and how 2026 is judged is committed before any 2026 file is opened. The agent builds and tests the code using 2023–2025 only. **The project owner runs every step that touches 2026.**

## Hard rules

- No 2026 file is opened, listed, loaded or processed by the agent. The owner runs the 2026 download, pipeline, scoring and metrics commands.
- Nothing is ever fit, tuned or selected on 2026 rows.
- The final models use exactly the recipe in D-019: same nine models, same hyperparameters, same seeds, no retuning, no re-selection, no new features. Using 2025 rows for this training is the planned final fit (D-019). It is not a reaction to 2025 results.
- `model-v1.1` and its weights stay untouched. The new set is `model-v2` in `models/final/`.
- 2026 predictions are produced once. After `results/phase18_predictions_2026.csv` exists, nothing that could change it may be rerun.
- The headline stays Huber ridge whatever 2026 shows.
- Stage files by name. Never `git add -A`.
- If a stop condition triggers, stop and report. Don't work around it.

## Step 0: Pre-registration (no 2026 access)

1. Confirm that `AGENTS.md` and `.github/copilot-instructions.md` contain the updated season rules (the owner replaced them before this phase). Quote the 2025 and 2026 rule lines from disk. If they still say "never read, load, process, or use data/holdout", stop and tell me.
2. Append the entries in `docs/prompts/phase_18_decisions.md` (D-019 to D-022) to the end of `docs/DECISIONS.md` verbatim.
3. Commit only `docs/prompts/phase_18.md`, `docs/prompts/phase_18_decisions.md`, `docs/DECISIONS.md`, `AGENTS.md` and `.github/copilot-instructions.md`:
   `Phase 18 pre-registration: final training recipe, 2026 scoring protocol`
4. Tag that commit `prereg-2026`. Print its hash and timestamp.

## Step 1: Readiness report (2023–2025 only, plus code and configs)

Report, without opening any file under `data/holdout/`:

1. The exact commands that download 2026 into `data/holdout/2026/` and run the pipeline stages (normalize, clean, extract, features, manifests) for 2026, as the code defines them. Include any flag the code requires to allow holdout access. Read code only.
2. Whether `configs/race_flags.json` has entries for 2026 races (mandated stint limits or mandatory-stop rules). Read the config only. If there are no 2026 entries, **stop here and tell me**. I'll check the 2026 regulations and give you the entries to add before anything is scored.
3. Whether `configs/split_manifest.json` already defines the final split (train 2023–2025, evaluate 2026). If yes, quote it. If not, add it exactly as D-019 describes.
4. The last five 2025 races by date, which become the early-stopping holdout under D-019.

## Step 2: Prove the training recipe (2023 + 2024 only)

Before training anything new, prove the code still reproduces the frozen backtest models.

- Run the exp2 training recipe from Phase 15/15.1 (2023 + 2024, last five 2024 races for early stopping) into a temporary directory, not `models/`.
- Compare every resulting weight file with `models/exp2/` using the hashes in `models/exp2/MANIFEST.json`. If a hash differs, compare arrays and report the max absolute difference.
- **Gate:** all nine models match byte-for-byte, or to max abs diff < 1e-12 with the cause stated. If not, stop and report. Training on 2025 with a recipe that no longer reproduces model-v1.1 would mean the final model isn't the one that was tested.

## Step 3: Train and freeze model-v2 (2023 + 2024 + 2025)

1. Train the nine models with the D-019 recipe on the 2023 + 2024 + 2025 common training sets. Write them to `models/final/`.
2. Each config records: training seasons, training races per season, preprocessing fit rows per season, early-stopping races, best epochs per seed, training time, and hyperparameters (which must equal model-v1.1's; add a test that asserts this).
3. Blends: 0.5 × Huber + 0.5 × component, with component paths pointing to `models/final/`.
4. Write `models/final/MANIFEST.json` with SHA-256 of every `weights.npz` and `config.json`, and add a test that fails if any hash changes.
5. Add a test proving the final training code never opens `data/holdout/`.
6. Commit the weights with `git add -f`, the manifest, configs, code and tests:
   `Phase 18: model-v2 trained on 2023-2025 with the frozen recipe`
7. Tag it `model-v2`.

## Step 4: Build the 2026 scoring and metrics CLI (tested on 2025 only)

Extend the Phase 16 scorer, or add `experiments/run_phase18.py`, with two owner-run modes.

**A) `--score-season 2026`**
- Uses the existing pipeline outputs for the season. If they're missing, exits and prints the exact pipeline command needed.
- Prints a structural summary before scoring: races, eligible events, common events, sequence rows, and every missing or dropped race with its rejection reasons. No target statistics.
- Scores **both** model sets with the no-fit guard on, using per-seed recurrent scoring (D-015):
  - `model-v2` (`models/final/`): all nine models. This is the official set.
  - `model-v1.1` (`models/exp2/`): all nine models, as the secondary comparison in D-020.
- Writes `results/phase18_predictions_2026.csv` (event_id, race_id, driver_id, actual target, one column per model per set, clearly prefixed `v2_` and `v11_`) and `results/phase18_predictions_2026.sha256`, and prints the hash.
- Refuses to run if either file already exists.
- Logs every run, including failures, to `reports/phase18_run_log.md`.

**B) `--metrics 2026`**
- Refuses unless the predictions file is committed, unmodified, and matches its `.sha256`.
- Computes exactly what D-020 lists, in that order, and writes `reports/phase18_final_test.md` plus figures `reports/figures/phase18_*.png`.

**Tests, using 2025 and existing predictions only:**
- `--score-season 2025` with `models/exp2/` into a temp directory reproduces every column of `results/phase16_predictions_2025.csv` to < 1e-9. This proves the 2026 scorer is the same scoring path as the backtest.
- A second scoring run into the same path is refused.
- `--metrics` refuses an uncommitted file and a hash-mismatched file.
- `--metrics` on the committed 2025 predictions reproduces the official 2025 result: Huber 0.522, B1 0.664, CI −0.193 to −0.094.
- The sensitivity filters remove exactly the intended races (test on 2025 race IDs).
- Every `fit` method raises under the no-fit guard.

Run the full suite and the audit. Commit by name: `Phase 18: 2026 scoring and metrics CLI, tested on 2025`. Then **stop** and give me:
- The Step 1 report, the Step 2 gate result, and the model-v2 training summary (rows, races, best epochs, times).
- Commit hashes and tags.
- The exact owner commands for Step 5, in order, with `git add -f` where files are gitignored.

## Step 5: Owner-run 2026 steps (for reference; the agent does not run these)

1. Download 2026 into `data/holdout/2026/` with the command from Step 1.
2. Run the pipeline stages for 2026 only.
3. Score once: `--score-season 2026`.
4. Commit the predictions, the hash file and the run log, before any metric.
5. Run `--metrics 2026`, then the tests and the audit.
6. Commit the report and figures, and tag it `final-2026`.

Crash rule (D-021): if the download or pipeline fails, the owner sends the full error to the reviewer. Fixes are limited to plumbing (paths, file names, dtypes, missing optional fields) and must be logged. Anything that changes eligibility rules, feature definitions, targets or models stops the phase.
