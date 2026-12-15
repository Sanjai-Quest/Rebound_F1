# Phase 16 decisions (pre-registered before any 2025 data is opened)

## D-011: Reference-pace check gates the backtest

**Decision.** Before 2025 is touched, check which laps feed `previous_mean_pace` and the target's reference pace. If the in-lap, out-lap, lap 1, SC/VSC laps or red-flag laps go into either reference for any event, the backtest stops. No fix is made inside Phase 16.

**Why.** The Phase 15.1 out-lap list showed safety-car laps (116–121 s), a restart lap and the in-lap in the prior stint for two Monaco 2024 stops. If those laps go into the reference, every "pace gain" in the data is partly a safety-car effect, not a tyre effect, and that's a problem across all races, not just Monaco. Scoring 2025 on a broken target would burn the one clean test on a flawed setup.

**Why stop instead of fixing it here.** A fix changes features and targets. That means retraining all nine models and freezing a new version (`model-v2`). Doing that inside the backtest phase would mix rebuilding with testing, which is exactly what the freeze is meant to prevent.

**Alternatives not chosen.**
- *Skip the check and score anyway:* faster, but if the bug is real, the 2025 result is meaningless and can't be redone cleanly once 2025 has been seen.
- *Fix it silently and retrain inside Phase 16:* blurs the line between building and testing.
- *Make yellow-flag and restart laps stop conditions too:* yellow flags are local and often barely affect lap time, so treating them as a hard stop would block the backtest over noise. They're reported, not gated.

## D-012: One-shot 2025 scoring protocol and official metric

**Decision.** The frozen `model-v1.1` models score 2025 once. Predictions are committed before any metric is computed. The official result is the MAE (seconds per lap) of Huber ridge versus B1 on all 2025 common events, with a 95% race-level bootstrap CI (2,000 resamples, seed 0) on the difference MAE(Huber) − MAE(B1). Huber "beat B1" only if that whole CI is below zero. The headline model stays Huber ridge whatever the result.

**Why one shot.** 2025 is the only season no decision has touched. If we look, adjust and look again, it turns into another tuning set and the result stops meaning anything. Committing predictions before metrics, and checking their hash at the end, makes that visible in git.

**Why MAE.** Seconds per lap are easy to read and match how strategy people talk ("we'll be half a second quicker"). MAE doesn't let a few freak stops dominate the way RMSE does. RMSE is still reported as a secondary metric.

**Why B1 as the comparison.** B1 (median of training targets) is the "no model" answer. If Huber can't beat it on unseen data, the features aren't adding anything. Comparing against the strongest neural model instead would answer a different question.

**Why race-level bootstrap.** Stops in the same race share weather, track, safety cars and strategy, so they aren't independent. Resampling single events would give CIs that are too narrow. Resampling whole races respects that structure.

**Why fix the verdict sentences in advance.** It removes any room to phrase a weak result as a win after seeing the numbers.

**Alternatives not chosen.**
- *Event-level bootstrap:* treats correlated stops as independent, so CIs come out too narrow.
- *A paired significance test (e.g. Wilcoxon):* gives a p-value but not an effect size in seconds, and still assumes independent events.
- *Switch the headline to whichever model wins 2025:* that would be picking the winner on the test set.
- *Score 2025 per race as it comes and stop early if results look bad:* adds forks in the path after seeing data.

## D-013: Monaco 2025 is a sensitivity cut, not an exclusion

**Decision.** All 2025 results are reported with every race included, and that's the official result. Every model-level number is also reported without Monaco 2025, labelled "sensitivity, not the official result."

**Why.** Monaco 2025 had a mandatory two-stop rule, so stop timing there was driven by the rule, not by tyre wear. Phase 15 already showed Monaco 2024 pace was deliberately managed, which produced the largest errors. Monaco 2025 is likely to be unusual too. Deciding now, before any 2025 numbers exist, how Monaco is handled keeps the choice honest. Deciding after seeing it hurt would be result-driven.

**Why keep it in the official number.** Dropping data you know will look bad, even for a good reason, makes the headline look better than the model is. The sensitivity cut shows how much Monaco moves the numbers without hiding anything.

**Alternatives not chosen.**
- *Exclude Monaco from the official result:* cleaner numbers, but it removes a real race because it's hard, and readers can't tell how much that flattered the model.
- *Ignore the issue and report only all races:* honest, but loses an easy explanation if Monaco drives a bad result.
- *Also cut every race with a safety car or red flag:* too many forks, and in F1 that would remove a big share of the season.

## D-014: Amended Step 2 reproduction tolerance (before 2025 access)

**Decision.** The Step 2 reproduction gate passes if: every non-recurrent model matches the saved 2024 predictions to < 1e-9 s; RNN V4 and LSTM V4 match to < 1e-4 s, with a diagnosed, benign cause (weight storage precision or floating-point operation order) and a 2024 MAE that differs from the saved column's MAE by < 1e-5 s; and each blend matches 0.5 × Huber + 0.5 × its component to < 1e-12 s, and matches any Phase 14 blend predictions or reported MAEs as described in the Phase 16 continuation instructions.

**Why.** The original 1e-9 limit didn't allow for recurrent models reloaded from disk. Observed gaps were 7.9e-5 s (RNN V4) and 4.0e-5 s (LSTM V4), about 6,000 times smaller than the model MAE, so they can't change any result. The blends were added in Phase 14 and have no column in the Phase 13 file. The amendment was made after Step 2 stopped and before any 2025 file was opened, so no 2025 result influenced it.

**Alternatives not chosen.** Keeping 1e-9 and re-saving the weights in float64 would change the frozen model-v1.1 files and require a new freeze. Dropping the check for the recurrent models would remove the proof that the scoring path is the one that produced the 2024 numbers.

## D-015: Recurrent ensembles are scored per seed, then averaged (supersedes D-014)

**Decision.** RNN V4 and LSTM V4 ensembles are scored by running each seed's rollout independently and averaging the final predictions, the same way Phases 13 and 14 evaluated and selected them. The Phase 16 scorer is corrected to do this, and the Step 2 reproduction gate goes back to the original strict limits: < 1e-9 s for all seven model columns, < 1e-12 s for the blend formula, and six-decimal agreement with the Phase 14 blend MAEs. D-014's looser recurrent tolerance is withdrawn.

**Why.** The 7.9e-5 s (RNN V4) and 4.0e-5 s (LSTM V4) gaps came from the first Phase 16 scorer averaging the seeds inside each rollout step. The rollout is nonlinear, so that's a different model from the one evaluated on 2024, and it also broke BL-RNN's agreement with Phase 14. Weight storage was ruled out: weights are float64 and a save/reload round trip changes predictions by exactly 0. Scoring per seed and then averaging reproduces Phase 13 to within 2.2e-16 s. The fix was made after Step 2 stopped and before any 2025 file was opened, and it changes only the scoring code, not any frozen model file.

**Alternatives not chosen.** Keeping D-014 and accepting the gap would mean scoring 2025 with a model that was never evaluated on 2024. Changing the ensemble class in src/models to average after the rollout would alter frozen code and require a new freeze.
