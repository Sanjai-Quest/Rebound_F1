# REBOUND: Decision Log

Why we built things the way we did, what we picked, and what we turned down. One section per phase. I add to it after every gate.

Save as `docs/DECISIONS.md`. This is the file to read before an interview.

Format for each entry:
- **Chose:** what we did
- **Why:** the reason, with numbers where we have them
- **Rejected:** the alternatives and why they lost

Decision IDs (D-001 and up) match the ones recorded in `docs/PROJECT_CONTEXT.md`.

---

## Phase -1: Picking the problem

### Predict post-pit-stop pace change
- **Chose:** Predict how much a driver's average pace changes in the two laps after a tyre change, compared with the three laps before it. Prediction is made at the end of the out-lap.
- **Why:** It's one narrow, measurable moment that matters strategically (it decides whether an undercut works). Every pit stop produces one labelled example, and public timing data has everything needed to compute the target.
- **Rejected:**
  - Race winner and championship prediction: crowded, and a model can look good just by learning that some teams usually win.
  - Final finishing positions: same problem.
  - Optimal pit-stop timing: crowded, and you can't observe what would have happened with a different strategy.
  - Generic next-lap time: too generic to be interesting on its own.
  - Qualifying cutoff (CutLine): only around 70 independent Q2 sessions, too few.
  - Wet-to-dry crossover: too little data.

### Target formula
- **Chose:** `target_pace_delta = mean(first 2 clean laps after the out-lap) − mean(last 3 clean laps before the pit-in lap)`. Negative means faster.
- **Why:** Averaging a few laps cuts lap-to-lap noise. The in-lap and out-lap are left out because time spent in the pit lane isn't race pace.
- **Rejected:**
  - Including the out-lap: dominated by pit-exit speed limits and tyre warm-up, not pace.
  - A single lap after the stop: too noisy.
  - Longer windows: more chance of a safety car or another stop spoiling the event.
  - Fuel-corrected lap times: the correction is an assumption, not a measurement.
  - A relative target (delta divided by lap length): tested in the 2023 probe and no better (0.598 s vs 0.585 s MAE).

---

## Phase 00: Environment and tools

### Python 3.12 + NumPy + pandas + Matplotlib + pytest
- **Chose:** Plain scientific Python. Versions: Python 3.12.10, NumPy 2.5.5, pandas 3.1.2, Matplotlib 3.11.2, pytest 9.2.0.
- **Why:** The data is small (about 78k laps over three seasons, 32 MB of raw JSON). Everything runs on a laptop CPU in seconds, and the libraries are standard enough that any reviewer can read the code.
- **Rejected:**
  - PyTorch and TensorFlow: unnecessary for models with a few thousand parameters, and they would hide the backprop the project wants to show.
  - scikit-learn: same reason. It's allowed only as an optional cross-check at the very end.
  - Polars: faster, but pandas is what interviewers and teammates know, and speed isn't a problem at this size.
  - Plotly: interactive charts aren't needed for reports. Streamlit covers interactivity later.

### venv, Git, local machine
- **Chose:** A Python `venv`, Git and GitHub, development on your laptop.
- **Why:** Simple, reproducible, and it caches data locally so nothing gets re-downloaded.
- **Rejected:**
  - Conda: heavier, and nothing here needs it.
  - Docker: overkill for one person and one machine.
  - Google Colab: sessions reset, data has to be re-fetched, and the project gets split across notebooks.

---

## Phase 01–02: Data source and download

### TracingInsights GitHub repos
- **Chose:** TracingInsights JSON repos for 2023, 2024, 2025 and 2026.
- **Why:** One consistent source per season, already holding lap times, sector times, compound, tyre life, pit in/out, track status and weather. Built from the official timing feed through FastF1, so the field meanings are documented. Licences are MIT (2023, 2024) and Apache-2.0 (2025, 2026), both of which allow use with attribution.
- **Rejected:**
  - OpenF1 API: the CSV and JSON links failed during setup, it only covers 2023 onwards, and the data comes split across many endpoints.
  - FastF1 directly: the earlier research reported that most of its data now needs an F1 TV subscription. That wasn't checked independently, but TracingInsights made it unnecessary anyway.
  - Jolpica (the Ergast successor): good for results, no per-lap tyre data.
  - Kaggle dumps: inconsistent across seasons and unknown provenance.

### Selective downloader instead of cloning
- **Chose:** Download only the needed files per race, with retries, atomic writes, SHA-256 checksums, pinned commit IDs and a manifest.
- **Why:** The full repos are gigabytes of telemetry and images we don't use. Checksums let the audit prove later that the raw data never changed.
- **Rejected:**
  - `git clone` of whole repos: slow and wasteful.
  - Downloading files by hand: not reproducible.

### Audit before downloading (Phase 01)
- **Chose:** Inspect every repo's structure and schema first.
- **Why:** The audit found that 2025 has no `session_laptimes.json` and no `session_info.json`. Without that, the pipeline would have failed or silently dropped a whole season. It also found missing values written as the text `"None"` and tyre life starting at 1, not 0.

### Separate holdout folder
- **Chose:** 2026 lives in `data/holdout/`, and every stage refuses to read it without an explicit flag.
- **Why:** Even looking at 2026 target distributions during development would bias decisions. A physical folder plus code guards makes accidental access hard.

---

## Phase 03: Normalisation

### One canonical schema across seasons
- **Chose:** Map every season's fields to the same named columns, in seconds.
- **Why:** 2023/2024 and 2025 come in different file layouts. One schema means everything downstream is written once.

### Weather kept as its own timestamped table
- **Chose:** Do not trust the weather values pre-attached to each lap.
- **Why:** The normalisation check found 18 laps (2024) and 23 laps (2025) where the attached weather sample came from after the lap ended. Using it would leak a little future information.

---

## Phase 04R: Lap quality layer

Phase 04 was skipped by the first agent. Its rules ended up inside the event extractor, so Phase 04R pulled them out.

### One module for all lap rules (`clean.py`)
- **Chose:** A single canonical lap table with flags (`is_clean_racing_lap`, `clean_fail_reason`, as-of weather, gap ahead, stint lap index). The extractor and feature builders read those flags.
- **Why:** Later phases need the same rules. Copying them would let definitions drift apart. The refactor had to reproduce the old event counts exactly; it did, apart from the explained rain changes below.
- **Rejected:** Deleting bad laps. Pit laps are needed to find stops, and SC laps are needed to explain rejections, so laps are flagged, never dropped.

### Backward as-of weather join
- **Chose:** Each lap takes the latest weather sample at or before its end time.
- **Why:** It's the only join with no future information. The median sample age came out at 30 s in every season, which is what a correct join looks like with one sample a minute.
- **Effect:** It caught Monaco 2023, where rain arrived around lap 50 and the old check missed it.

### Missing rain never means dry
- **Chose:** A `rainfall_source` column, with unknown rain making a lap unclean.
- **Why:** Without this, a failed weather join for 2025 would have quietly switched off the rain filter for the whole backtest season. In the end all three seasons joined cleanly.

### Gap ahead counts lapped cars
- **Chose:** The gap to whichever car crossed the line just before, on any lap.
- **Why:** Dirty air comes from the car physically in front, not only from cars racing you for position.

### No race-progress feature
- **Chose:** Leave out `lap / scheduled_laps`.
- **Why:** 2025 has no verified scheduled race distances. The maximum lap number in the data is future information for red-flag shortened races. Lap number and tyre age cover most of the same ground.

---

## Phase 05: Event extraction

### Eligibility separate from evaluability
- **Chose:** `prediction_eligible` uses only what's known at the end of the out-lap. `target_evaluable` checks the two target laps afterwards.
- **Why:** If a safety car appears after the stop, the model couldn't have known that in advance. Dropping those events up front would quietly make the test easier than real life. They're kept and reported separately: about 7% of eligible events in 2023.
- **Rejected:** One combined filter, which introduces future-selection bias.

### Verified tyre swap rule
- **Chose:** A stop counts if the compound changed, or the new set is fresh, or tyre life restarted.
- **Why:** This rejects drive-through penalties and red-flag queue entries where the same tyres went back out. The 36 unexplained cases in 2024 all kept counting tyre life, so no real tyre change is being lost.

### Dry, green-flag stops only (v1)
- **Chose:** SOFT/MEDIUM/HARD only. No SC, VSC or red flag in the window. No rain.
- **Why:** Safety-car stops are a different situation: the field is bunched and the stop is cheap. Wet stops are too rare to model. Both can be added later as separate studies.

### No bridging over bad laps
- **Chose:** The three pre-stop laps must be exactly pit_in−3 to pit_in−1.
- **Rejected:** Skipping a bad lap to find three good ones. That makes windows look cleaner than they are and mixes in older tyre states.

---

## D-001: Train the LSTM on laps, score it on pit stops

- **Chose:** Train the recurrent models on lap-level windows ("5 clean laps → next lap", about 13–16k per season). Score them on the pit-stop events through a two-lap rollout.
- **Why, from the 2023 probe (leave-one-race-out, 380 events):**
  - Predicting the median every time gives 0.585 s MAE.
  - The best ridge model gave 0.559 s.
  - The shape of the three pre-stop laps barely helped (0.644 → 0.631 s).
  - Lap noise puts a floor of about 0.24 s under any model.
  - There are about 400 events per season but 12,000+ clean-lap windows.

  An LSTM trained only on events would have too little data and almost no sequence signal.
- **Rejected:** An event-only LSTM as the main model. It's still trained in Run 2 as a comparison, so the project can show whether this decision paid off.

## D-002: Yellow flags on pit laps don't reject an event

- **Chose:** A single-sector yellow on the pit-in or out-lap is allowed, and flagged with `pit_window_yellow`. Yellows on the target laps or the three pre-stop laps still reject.
- **Why:** The in-lap and out-lap aren't part of the target calculation. The old rule threw away about 10% of candidates for no reason; the fix restored 14 events (2023) and 13 (2024).

## D-003: Sequence windows may jump one pit stop anywhere

- **Chose:** A window can skip one verified pit stop, including right before the target lap. History features are known at the end of the last history lap. Target-lap context (which tyre is fitted) is known at the start of the target lap.
- **Why:** Otherwise the LSTM never sees "old tyres, then first lap on new ones", which is exactly what REBOUND predicts. My Phase 07 prompt was ambiguous here and the agent took the strict reading. 07.1 fixed it.

---

## Phase 06: EDA

### 2023 only for anything involving the target
- **Why:** 2024 is for choosing models, 2025 is the backtest and 2026 is the final test. Looking at their targets early would bias the choices.

### Spearman, not Pearson
- **Why:** The target has heavy tails. Spearman isn't thrown off by a few extreme stops.

### Qatar 2023 flagged, not removed
- **Chose:** Keep it, and report every result with and without it.
- **Why:** The 18-lap tyre limit forced every stop. Its median gain was 0.79 s against 1.33 s elsewhere, which makes sense because the tyres being replaced were young. That's real physics, not bad data. Qatar 2025 had a 25-lap limit, so the backtest has the same issue.

---

## Phase 07: Features

### Fixed encodings only, no fitted scaling in the data
- **Chose:** Compound ordinal (SOFT=0, MEDIUM=1, HARD=2) and fixed one-hots. All scaling happens inside model training, fitted on the training split.
- **Rejected:** Scaling the dataset once up front, which leaks evaluation-season statistics into training.

### Circuit prior uses the previous season only
- **Chose:** The median gain at the same circuit last season.
- **Why:** Race-to-race differences explain about 26% of target variance. Last season's value is known before the race starts.
- **Cost:** It's empty for 2023, since there's no 2022 data, so ridge can't learn it in the first experiment. It's still used directly as baseline B3.

### Race context counts only finished stops
- **Chose:** The median gain of other drivers' stops in the same race whose second lap after the stop ended before our prediction time.
- **Why:** A live, legal estimate of how much tyres matter today.

### Rollout set gives no real first-lap time
- **Chose:** To predict the second lap after the stop, the model must use its own prediction for the first.
- **Why:** At the end of the out-lap the first lap hasn't happened yet. Feeding the real one is the easiest leak to make in this project, and this data layout makes it impossible.

### File formats
- **Chose:** CSV for tables, `.npz` for arrays, JSON for configs.
- **Rejected:**
  - Parquet: smaller and faster, but it adds a dependency and the files aren't readable by eye. Size isn't a problem here.
  - HDF5: same trade-off.
  - Pickle: unsafe to load, and tied to Python versions.

### Future-perturbation test
- **Chose:** Randomly change every lap after the prediction time and assert that no feature changes.
- **Why:** The most direct proof that nothing leaks. It's stronger than reading the code.

---

## Phase 08: Locking it down

### Splits in a file
- **Chose:** `configs/split_manifest.json`:
  - train 2023 → evaluate 2024 (development)
  - train 2023–24 → evaluate 2025 (backtest)
  - train 2023–25 → evaluate 2026 (final)
  - plus leave-one-race-out folds inside 2023
- **Why:** Nobody can quietly change a split. Seasons follow time, so the test always comes from the future.
- **Rejected:**
  - Random splits of laps or events: neighbouring laps would end up in both train and test.
  - Random K-fold on races across all seasons: it would train on the future to predict the past.

### Common evaluation set
- **Chose:** Every model is scored on the same events: target-evaluable and present in the rollout set. That's 349 events (2023), 441 (2024) and 375 (2025).
- **Why:** Comparing models on different event sets means nothing.

### One-command pipeline and a 10-check audit
- **Why:** `run_pipeline.py` rebuilds everything and a repeat build is byte-identical. The audit checks split overlap, target columns in features, as-of rules, the circuit prior, race context, holdout access and raw checksums.

### Phase 08.1: check values, not just file bytes
- **Chose:** When Phase 08 reported that 13 output files differed from a snapshot, we rebuilt the Phase 07 commit (`fbf2d33`) in a separate git worktree and compared every value. CSVs were compared to a 1e-9 tolerance. Arrays were compared with `np.array_equal`.
- **Result:** All 13 files were byte-identical to the Phase 07 rebuild. The snapshot had been taken from stale files on disk. Phase 08 changed no data. Its code changes were trailing spaces in `clean.py` and a season-subset option in `build_features.py`.
- **Audit fix:** The first `audit.py` failure was `ModuleNotFoundError: No module named 'src'`. The fix was a path line; no check was removed or loosened.
- **Why bother:** "The files changed" can mean harmless metadata or changed features. Only a value-level comparison against a known commit tells you which.
- **Rejected:** Accepting the agent's summary without proof, or re-snapshotting and moving on. Either would have left a doubt sitting under every later result.

### Final dataset sizes (after D-003)
| Season | Eligible | Evaluable | Common eval set | No-Qatar | Sequence windows | Rollout events |
|---|---:|---:|---:|---:|---:|---:|
| 2023 | 433 | 391 | 349 | 324 | 13,818 | 384 |
| 2024 | 495 | 467 | 441 | 441 | 16,176 | 468 |
| 2025 | 425 | not inspected | 375 | 354 | 15,826 | 399 |

D-003 added 367 windows in 2023 and 456 in 2024. That's roughly one per clean pit stop, as expected.

---

## Tooling decisions

### Antigravity → VS Code agent mode
- **Chose:** VS Code with the Copilot agent from Phase 04R onwards. The switch was your choice.
- **What we did to make the switch safe:**
  - an onboarding run that changed no code and only checked environment, git, data and tests
  - `AGENTS.md` and `.github/copilot-instructions.md` holding the permanent rules

### Prompts are files, and they never change
- **Chose:** Each phase prompt is saved in `docs/prompts/`. Amendments go in `PROGRESS.md`.
- **Why:** So you can always see exactly what the agent was told.

### Gates
- **Chose:** The agent stops after every phase or run, and I review its output before the next one.
- **Why:** Errors caught early are cheap. The gates caught the 2025 rain-filter gap, the hidden pit-lap counts, the yellow rule and the pit-jump rule.

### D-004: The agent writes the models
- **Chose:** From Phase 09 the agent implements and trains all models. You steer and approve.
- **Why:** You chose speed.
- **Kept:**
  - NumPy-only models with hand-written backprop and gradient checks; it costs you nothing now that the agent writes it, and it's the stronger resume line
  - two hard gates in chat: confirm the frozen models before 2025, and type "open 2026" before the final test
- **Cost:** You need to be able to explain the work. The explain-it sheet after Run 4 covers that.

### No local LLM in the model
- **Chose:** No LLM anywhere in the prediction path.
- **Why:** Lap times are numbers, and a model of a few thousand parameters is the right size. A billion-parameter LLM would be slower, worse and impossible to defend.
- **Parked:** A small local model (via Ollama) writing one-line commentary in the replay app, with every number coming from REBOUND. Only after the models are done.

---

## Getting D-004 past the agent

- **What happened:** The Copilot agent refused Phase 09 four times, even after you authorised it in chat.
  - Instruction files outrank chat messages for this agent.
  - Old "the student writes every model" lines were still in `AGENTS.md`, `.github/copilot-instructions.md`, `docs/PROJECT_CONTEXT.md`, `docs/PROGRESS.md` and `README.md`. The first edit only added the new rule next to them, so the agent kept obeying the stricter one.
  - Even after the files were fixed, the open chat kept quoting the old text from its own memory of the session.
- **Chose:** Find every leftover line with a search, rewrite or delete each one, commit, then run *Developer: Reload Window* and open a new chat. Finally, ask the agent to quote two specific lines from disk before starting, to prove it's reading the current files.
- **Lesson for later phases:** When you change a rule, remove the old wording everywhere instead of adding a new line beside it. And reload the window after editing instruction files.

---

## Phase 09: Metrics and baselines

### Race-level bootstrap for error bars
- **Chose:** Resample whole races, not individual events, when computing the 95% CI for MAE.
- **Why:** Events within one race share weather, track and fuel effects, so they aren't independent. Resampling events would pretend we have far more independent evidence than we do, and the intervals would look too narrow.
- **Rejected:** An event-level bootstrap (too optimistic). A normal-approximation formula (assumes errors are bell-shaped, and these have heavy tails).

### Baseline set
- **Chose:** Five baselines:
  - B0 zero (no change)
  - B1 training median
  - B2 median per compound change
  - B3 last season's circuit median
  - B4 median of earlier stops in the same race
- **Why:** Each one tests a simple idea a model must beat: does the stop matter, the typical gain, the tyre choice, the track, today's conditions. If a neural network can't beat these, it hasn't learned anything useful.

### Results
| Setup | n | B1 median | Best baseline | Spread of B1–B4 |
|---|---:|---:|---|---|
| A: leave one race out, 2023 | 349 | 0.541 s [0.457, 0.638] | B1 | 0.541–0.565 s |
| B: train 2023 → test 2024 | 441 | 0.639 s [0.547, 0.726] | B3, 0.634 s | 0.634–0.639 s |

- B1 inside 2023 (0.541 s) came in lower than my probe's 0.585 s. The common evaluation set keeps only events with 5 clean laps before the stop, which are cleaner stops.
- In Setup B, all four non-zero baselines are within 0.005 s of each other. That's noise, not a ranking.
- 2024 is harder than 2023 (0.639 vs 0.541 for the same baseline). Phase 10 checks whether that's a level shift or more spread.

### Bar for Phase 10
- **Chose:** Every model is compared against B1 (the reference) and against the best baseline, using a **paired** race-level bootstrap of the MAE difference.
- **Why:** The individual intervals overlap for almost every pair because some races are hard for every model. A paired test removes that shared difficulty and asks the real question: on the same events, is model A better than model B?
- **Rejected:** Declaring B3 the bar on its own. Its 0.005 s lead over B1 is well inside the noise. Simply checking whether two intervals overlap is too blunt to separate close models.

### Committing result CSVs
- **Chose:** Force-add the small result CSVs to git, even though `results/` is gitignored.
- **Why:** They're kilobytes. Anyone viewing the repo can see the numbers without rerunning anything, and the history shows how results changed phase by phase.

---

## Phase 10: Ridge, paired test, circuit-prior fix

### D-005: no circuit prior across forced-stint races
- **Chose:** `circuit_prior_*` becomes NaN when either the current race or last season's race at that circuit had a mandated stint limit.
- **Why:** 2024 Qatar was taking its prior from 2023 Qatar, where an 18-lap limit forced every stop and the median gain was 0.79 s against 1.33 s elsewhere. 2025 Qatar (25-lap limit) would take its prior from an unlimited 2024 race. Neither comparison is fair. The stint limits are announced before the race, so the rule leaks nothing.
- **Note:** This change was made after seeing 2024 results. That's allowed for the validation season, and it's logged here. It's based on a known regulation, not on tuning toward a better score.
- **Rejected:** Dropping Qatar from the data (it's real racing), or leaving the contaminated prior in.

### Ridge regression details
- **Chose:** Closed-form ridge solved with `np.linalg.solve`, plus a Huber version fitted by reweighted least squares. Median imputation plus missing-indicator columns, standardisation, all fitted per training fold. λ chosen by nested leave-one-race-out.
- **Why:**
  - Closed form is exact and instant at this size.
  - `solve` is numerically safer than inverting the matrix.
  - Huber stops a handful of extreme stops from dragging the fit.
  - Nested selection means λ is never picked using the race being scored.
- **Rejected:**
  - Gradient descent for ridge: slower, same answer.
  - Lasso: no closed form, and with about 40 features there isn't much to select away.
  - Choosing λ on 2024 directly: allowed, but it would make the 2024 score optimistic. Inner CV on 2023 keeps 2024 honest.

### D-005 result
- Changed only the circuit-prior fields of 4 events in 2024 (Qatar) and 21 in 2025 (Qatar). Every other output matched to 1e-9.
- The rebuilt sequence arrays differed by less than 1.5e-14, which is floating-point rounding, not a data change.
- B3 moved from 0.6336 to 0.6359 s. That's expected, since the contaminated prior had been helping slightly by luck.

### Results: ridge is the first model to beat the median
Paired difference is model MAE minus B1 MAE. Negative means the model is better.

| Setup | B1 | Plain ridge | Huber ridge | Paired, ridge vs B1 |
|---|---:|---:|---:|---|
| B: 2023 → 2024 | 0.639 | 0.522 | **0.518** | −0.117 [−0.166, −0.071] |
| B, no mandated races | 0.628 | **0.508** | 0.509 | −0.120 [−0.171, −0.076] |
| A: inside 2023 | 0.541 | **0.475** | 0.486 | −0.066 [−0.139, −0.004] |
| A, no Qatar | 0.517 | **0.475** | 0.478 | −0.042 [−0.100, +0.006] |

- **On 2024, ridge beats the median clearly.** About 0.12 s better, with the whole paired interval below zero, with and without Qatar.
- **Inside 2023 the win is smaller.** The interval only just clears zero with Qatar and touches zero without it. With 21 training races per fold there's less data to learn from.
- **Huber and plain ridge are tied.** Robust fitting didn't buy anything measurable.
- **The four simple baselines are tied with each other** (paired differences all within ±0.005 s on 2024). B2 is measurably *worse* than B1 inside 2023 (+0.025 s, interval above zero): per-compound medians are too noisy with this little data.

### Why 2024 is harder: a level shift
- 2023 median gain 1.29 s (IQR 0.86). 2024 median gain 1.47 s (IQR 0.97).
- B1, trained on 2023, misses 2024 by +0.22 s on average: it predicts too small a gain.
- So stops gained about 0.17 s more in 2024, with more spread.
- Ridge can follow part of that shift through its features (tyre age, stint loss, out-lap time), which is part of why its advantage is larger on 2024 than inside 2023. That's legitimate: the features describe the stop, they don't know the season.
- Monaco 2024 is the worst circuit for B1 (2.13 s MAE, only 6 events). After the lap-1 red flag almost nobody pitted, so the few stops there are unusual.

### New bar for every later model
- **Chose:** A model must beat **Huber ridge** (0.518 s on 2024) in a paired test, not just B1.
- **Why:** If an MLP or LSTM only beats the median, it hasn't shown that being nonlinear or sequential adds anything. Ridge already captured the easy gains.
- **Rejected:** Keeping B1 as the only bar. Every trained model would "win" and the comparison would say nothing.

### Process note
- The agent installed this decision log from the text you pasted in chat, after checking its headings, because the file wasn't in the repo yet.
- `docs/prompts/phase_10.md` was never saved. It should be added to the repo so every prompt is on record.

---

## Phase 11 (planned): Training utilities, gradient checks, MLP

### First fix the 2024 no-Qatar count
- 2024's no-Qatar evaluation set went from 441 to 439 events between Phase 08 and Phase 10, without being asked for.
- The documented rule excludes races with a **mandated stint limit**. 2024 Qatar had none, so nothing in 2024 should be removed.
- Phase 11 finds the cause, restores the rule if it drifted, and adds a test so it can't drift again.

### MLP design
- **Chose:**
  - One hidden layer (16 or 32 units), ReLU, Huber loss, Adam.
  - Weight decay chosen from three values.
  - Early stopping on the last 5 races of the training season by date.
  - The output bias starts at the training median, so training starts from B1.
  - Predictions are averaged over 5 seeds.
- **Why:**
  - With about 350 training events, one small layer is the most capacity the data can support.
  - Starting from the median means the network only has to learn corrections.
  - Averaging seeds removes the luck of initialisation.
  - Validating on the latest races mimics predicting the future.
- **Rejected:**
  - Deeper networks: they'd overfit 350 events.
  - Dropout: weight decay plus early stopping is enough at this size, and it's simpler to check gradients without randomness in the forward pass.
  - Random validation events: they leak within a race.
  - Refitting on train + validation after early stopping: the stopping epoch no longer means the same thing with more data.

### Gradient checks before any training result counts
- **Chose:** Compare every analytic gradient with finite differences (relative error < 1e-6). Also test that the check fails when a gradient line is deliberately broken.
- **Why:** A wrong gradient still lets training run and the loss go down a bit, so a bug can hide behind a plausible score. The broken-gradient test proves the check can actually catch one.

---

## Decided for Phases 09–18 (to be confirmed at each gate)

| Decision | Chose | Rejected, and why |
|---|---|---|
| Main metric | MAE in seconds, plus RMSE and a race-level bootstrap 95% CI | Accuracy (not a classification problem); R² alone (hides the size of errors) |
| Reference baseline | Median of training targets (it minimises MAE) | Mean (minimises squared error, not MAE) |
| Linear model | Closed-form ridge, plus a Huber version fitted by reweighted least squares | Plain least squares (unstable with correlated features); gradient descent for ridge (slower, same answer) |
| Missing values | Median imputation plus a missing-indicator column, fitted per training fold | Dropping rows (loses data); a global fill (leaks) |
| Neural loss | Huber, δ = 0.5 s | MSE (outlier stops dominate it) |
| Early stopping | Last 5 races of the training season | Random validation events (leaks within a race) |
| Neural reporting | 5 seeds, mean ± std | One seed (luck looks like skill) |
| Correctness | Finite-difference gradient checks, relative error < 1e-6 | Trusting the loss going down |
| Model pick | Lowest 2024 MAE; if CIs overlap, the simpler model | Picking on 2025 or 2026 (both single-use tests) |
| Replay app | Streamlit | Next.js (prettier, but days slower; it can come later for the portfolio) |

---

## Open questions

- Does the MLP beat Huber ridge on 2024?
- Does the LSTM rollout beat ridge by more than the CI width on 2024?
- Does the circuit prior help once 2024 is in the training data (2025 backtest)?
- How much does the 2026 regulation change (narrower tyres, active aero) move the target itself?