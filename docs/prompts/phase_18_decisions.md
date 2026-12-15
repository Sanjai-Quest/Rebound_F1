# Phase 18 decisions (pre-registered before any 2026 data is opened)

## D-019: Final training recipe (model-v2)

**Decision.** The final models are the same nine models as `model-v1.1`, retrained on the 2023 + 2024 + 2025 common training sets with identical hyperparameters and seeds: Huber ridge α = 100, δ = 0.5; B1 as the median of the pooled training targets; MLP, E2, RNN V4 and LSTM V4 with their frozen settings; blends fixed at 0.5. Models with early stopping use the last five 2025 races by date as a race-disjoint stopping holdout, mirroring the last five 2024 races in `model-v1.1`. Preprocessing is fit on each model's fit rows only. Before training, the recipe must reproduce `model-v1.1` exactly from 2023 + 2024. The new set is frozen as `model-v2` with SHA-256 hashes before 2026 is opened.

**Why this doesn't break D-016.** D-016 forbids changing models *because of* 2025 results. This retraining was in the project plan (`PROJECT_CONTEXT.md`: final training on 2023–2025, final evaluation on 2026) before any 2025 result existed, and it uses the recipe frozen before 2025 was opened. Nothing is retuned, re-selected or reweighted. 2025 only adds training rows.

**Why retrain at all.** A model used in 2026 would in practice be trained on every season available. 2025 is the closest season to 2026, and the learning curve showed Huber ridge and the MLP still improving with more races.

**Alternatives not chosen.**
- *Use `model-v1.1` unchanged for 2026 (the D-017 plan):* skips the planned final fit and leaves the newest season out. It's kept as a secondary comparison instead (D-020), which shows directly whether adding 2025 helped.
- *Retune hyperparameters on 2023–2025:* 2025 has already been seen as a test set, so any tuning on it would be choosing on test data.
- *A new early-stopping scheme (for example random races):* changes the recipe. Mirroring the exp2 scheme keeps the training process the same as the one that was tested.

## D-020: 2026 scoring protocol and official metric

**Decision.** `model-v2` scores 2026 once. Predictions are committed with their SHA-256 before any metric is computed.

**Official result.** MAE (seconds per lap) of Huber ridge versus B1, both from `model-v2`, on all 2026 common events, with a 95% race-level bootstrap CI (2,000 resamples, seed 0) on MAE(Huber) − MAE(B1). The verdict is exactly one of:
- "Huber ridge beat B1 on 2026: the 95% CI of the MAE difference is entirely below zero."
- "Huber ridge did not clearly beat B1 on 2026: the 95% CI of the MAE difference includes zero."
- "Huber ridge was worse than B1 on 2026: the 95% CI of the MAE difference is entirely above zero."

**Secondary, in this order:**
1. All nine `model-v2` models: MAE, RMSE, median absolute error, mean bias, share of stops within 0.25, 0.5 and 1.0 s/lap, prediction SD next to actual SD, Pearson r, and race-bootstrap CI for MAE.
2. `model-v1.1` scored on the same 2026 events, all nine models, and the paired race-bootstrap CI of MAE(v2 Huber) − MAE(v1.1 Huber). This answers whether adding 2025 helped.
3. Side-by-side MAE for each model: 2024 (Setup B), 2025 (exp2) and 2026 (v2).
4. Per-race MAE for Huber, B1 and E2.
5. Mean actual target in 2026 compared with 2023–2025, and each model's mean bias, to show any level shift from the new regulations.
6. Calibration by prediction decile for Huber, and the 10 largest Huber errors with recorded context only.
7. Race-time reading of Huber's MAE over the two-lap window.

**Sensitivity, labelled "sensitivity, not the official result":**
- Without Monaco 2026.
- Without any 2026 race flagged in `configs/race_flags.json` with a mandated stint limit or mandatory-stop rule, if there are any.

**Why the same protocol as 2025.** It makes the two tests directly comparable and removes any room to choose a metric or cut after seeing 2026.

**Alternatives not chosen.**
- *Score only `model-v2`:* loses the cleanest evidence on whether newer data helps under new regulations.
- *Make `model-v1.1` the official set:* contradicts the project plan's final-fit stage.
- *Event-level bootstrap or a p-value test:* same reasons as D-012.

## D-021: Owner-run 2026 steps and the crash rule (supersedes D-017)

**Decision.** The agent writes and tests all code using 2023–2025 only. The project owner runs the 2026 download, the 2026 pipeline, the one-shot scoring and the metrics. If the download or pipeline fails before predictions exist, only plumbing fixes are allowed (paths, file names, dtypes, missing optional fields), and every attempt and fix is logged in `reports/phase18_run_log.md`. A fix that would change eligibility rules, feature or target definitions, preprocessing or models stops the phase. That decision goes back to the owner and reviewer, and any change needs a new pre-registration before scoring.

**Why.** 2026 is the last unseen season. The agent's instructions keep it away from holdout data, and the owner running the commands means nobody tunes anything between seeing 2026 and reporting it. The crash rule keeps "making it run" separate from "changing what's measured".

**Supersedes D-017**, which planned to score 2026 with `model-v1.1`. That plan was written before the final-fit stage in `PROJECT_CONTEXT.md` was taken into account.

**Alternatives not chosen.**
- *Let the agent run 2026:* its instructions forbid it, and an agent that can rerun steps makes the one-shot rule harder to prove.
- *Allow any fix needed to make 2026 run:* a change to eligibility or features after seeing 2026's structure could be shaped by what the data looks like.

## D-022: What a regulation-change result will and won't mean (stated in advance)

**Decision.** 2026 brings new chassis, power-unit and tyre rules. The results will be read as follows, decided now:

- A **level shift** (2026 stops gaining more or less on average than 2023–2025) is expected to show up first as bias in B1 and Huber. It is reported as a finding about the new era. Nothing is recalibrated on 2026.
- If Huber ridge **still beats B1**, the features capture tyre and stint effects that carry across eras.
- If it **doesn't**, the honest reading is that the model is tied to the 2023–2025 cars, and the report says so. It doesn't search for a subset where it wins.
- Comparing `model-v2` with `model-v1.1` shows whether the newest season helps in a new era, whatever the main verdict.

**Why write this now.** After seeing the numbers, it's tempting to explain a bad result away or oversell a good one. Writing the interpretation down first keeps the report honest.

**Alternatives not chosen.**
- *Recalibrate on early 2026 races and test on later ones:* a different study, and it would use 2026 for fitting.
- *Report only if the result is good:* not an option.

## D-023: 2026 race flags and holdout-season pipeline support (before 2026 access)

**Decision.** configs/race_flags.json gets "2026_qatar_grand_prix" with a 27-lap mandated stint limit, from Pirelli's pre-race announcement for the 2026 Qatar GP. No other 2026 race had a lap-count stint limit; Bahrain and Saudi Arabia were cancelled (22 races). Monaco's 2026 two-stop rule stays unflagged, consistent with 2025, and is covered by the D-020 without-Monaco sensitivity cut. The pipeline stages are extended to accept 2026 only behind the existing holdout authorization flag, with no change to any cleaning, eligibility, feature or target rule. This is proven by rebuilding 2023–2025 and matching every existing processed output.

**Why.** D-005 makes the circuit prior empty for races with a mandated stint limit, so the flag must be set from public pre-race regulations before 2026 is processed. Extending the pipeline is plumbing; the rebuild check proves it changes nothing that was measured.

**Alternatives not chosen.** Guessing 2026 race IDs from the calendar (names may not match the pipeline's IDs). Flagging Monaco as a stint limit (it isn't one, and it would differ from how 2025 was treated). Letting the agent open 2026 to list races (forbidden by AGENTS.md).

## D-024: The pipeline-change gate compares old code with new code (amends D-023, before 2026 access)

**Decision.** The D-023 rebuild gate compares a 2023-2025 rebuild made with the modified pipeline against a rebuild made with the unmodified code at b9627ca, run the same way: CSVs to 1e-9, arrays exactly. A rebuild-vs-disk comparison is reported separately and does not gate the phase on its own. The models trained in Step 3 use the processed files on disk, and Step 2 proves those still reproduce model-v1.1 exactly.

**Why.** The first gate compared the modified rebuild with files on disk and failed on rollout_2023.npz X_hist. That comparison can't tell a change in the code apart from small floating-point differences between an old build and a new one (Phase 10 recorded rebuild differences of up to 1.5e-14 in sequence arrays). Comparing old code with new code isolates the change.

**Alternatives not chosen.** Loosening the tolerance against the on-disk files (it would hide a real change if there were one). Rebuilding the on-disk files (they are the inputs model-v1.1 and model-v2 are trained from, and replacing them would break the recipe check in Step 2).

## D-025: Post-test bookkeeping fixes (no change to results)

**Decision.** After the owner-run 2026 steps, one test failed and audit check 9 reported FAIL, and `final-2026` was tagged on that commit. Neither failure involved data, models or predictions. The test compared the model-v1.1 record with split-rule text that the 2026 pipeline support had reworded, and check 9 flagged the authorized, logged holdout access that Phase 18 required. The test now compares against the split rules at tag model-v1.1, and check 9 accepts only authorized holdout access logged after prereg-2026. `final-2026` stays where it is because it's already pushed. `final-2026.1` marks the commit where the full gate passes. The predictions file (SHA-256 08ed84d2…3a7d), the metrics and the verdict are unchanged.

**Why.** The project rule is "never commit while any test fails". The record should show where that slipped and that it was fixed without touching the result.

**Alternatives not chosen.** Moving the pushed `final-2026` tag (rewrites published history). Editing configs/frozen_model.json to match (alters the model-v1.1 record).

## D-026: Correction to D-023 — the 2026 Bahrain Grand Prix was held at Sepang

**Correction.** D-023 says Bahrain and Saudi Arabia were cancelled and the 2026 season had 22 races. Bahrain was cancelled in April but rescheduled: F1 announced in July that the Bahrain Grand Prix would run at Sepang International Circuit, Malaysia, on 4 October 2026. The season had 23 races. The pipeline's 23 normalized races and the 10 Bahrain stops in the 2026 predictions are correct race data and stay in every result.

**Effect on race flags: none.** No lap-count stint limit was imposed at Sepang, so Qatar (27 laps) remains the only flagged 2026 race.

**Effect on features.** circuit_id is derived from session_info. No effect.

**Why it was caught late.** The reviewer checked the calendar against news of the April cancellation and missed the July rescheduling. The pipeline's race count was right.
