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

## Phase 11: Training utilities, gradient checks, MLP

### The 2024 no-Qatar bug
- **Cause:** The Phase 10 experiment script removed every race with "qatar" in its name, on top of the manifest's correct rule. That dropped two normal 2024 Qatar stops (BOT 24–25, RUS 23–24) from the no-mandated set (441 → 439).
- **Fix:** The filter by name was deleted, so the set is defined only by `race_flags.json`. The Phase 09–10 no-mandated rows were re-run, and a test now checks that 2024 Qatar events stay in.
- **Lesson:** Define "which events count" in exactly one place. A second, informal filter in an experiment script drifts without anyone noticing.

### Process note
- `docs/DECISIONS.md` was again installed from pasted chat text, and the agent edited it to match.
- From Phase 12 on, the prompt forbids the agent from editing this file. You save it directly, so the log stays exactly as written by the reviewer.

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
- **Result:** The largest relative errors were 4e-9 (W1), 7e-7 (b1), 2e-9 (W2) and 1e-9 (b2), all under 1e-6. b1 is the closest to the limit, which is normal with ReLU: finite differences get less precise near the point where a unit switches on or off.

### Results: the MLP loses to ridge
| Setup | MLP | vs B1 | vs Huber ridge |
|---|---:|---|---|
| B: 2023 → 2024 | 0.552 | −0.087 [−0.119, −0.057] | **+0.033 [+0.016, +0.052]** |
| B, no mandated races | 0.553 | −0.079 [−0.108, −0.053] | +0.041 [+0.017, +0.066] |
| A: inside 2023 | 0.517 | −0.024 [−0.062, +0.010] | +0.031 [−0.019, +0.080] |
| A, no Qatar | 0.477 | −0.040 [−0.085, −0.011] | −0.002 [−0.033, +0.031] |

- On 2024 the MLP beats the median but is **measurably worse than Huber ridge**, by about 0.03–0.04 s, with the whole interval above zero.
- Inside 2023 it's tied with ridge.
- The chosen configuration was the smallest network with the strongest regularisation in the grid (16 units, weight decay 0.01). The data is telling us it wants something close to linear.
- **Conclusion:** With about 300 training events, nonlinearity on event features doesn't pay. Ridge stays the event-level model to beat.
- **Runtimes:** 63 s for Setup B, 264 s for Setup A, well inside the 15-minute budget.

### Rejected: tuning the MLP until it wins
- Phase 12 extends the grid once, because the choice sat on its edge, and then stops whatever happens.
- Searching until the MLP beats ridge on 2024 would mean selecting on the evaluation season, and the 2024 numbers would stop being honest.

---

## Phase 12: Lap-level models, vanilla RNN, rollout

### Renumbering
- Gradient checks were finished in Phase 11.
- Phase 12 is now the RNN plus rollout, Phase 13 the LSTM, Phase 14 model selection.

### A lap-level ridge control
- **Chose:** Train a ridge model on exactly the same lap windows as the RNN (flattened history plus context), and roll it out the same way.
- **Why:** The RNN differs from event-level ridge in two ways at once: it trains on about 13,000 laps instead of about 300 events, and it uses recurrence. Lap ridge changes only the first, so comparing the three separates the two effects:
  - lap ridge vs event ridge: does training on laps help?
  - RNN vs lap ridge: does recurrence help on top of that?
- **Rejected:** Comparing the RNN only with event-level ridge. A win or a loss couldn't be explained.

### Lap-level baselines
- **Chose:** L0 (next lap = last lap) and L1 (median change per jump type, split by new compound for the first lap after a stop).
- **Why:** Most lap windows are ordinary stint laps, where "same as last lap" is already very good. A lap model has to beat that on the rebound case (jump position 5), not just overall.

### Rollout tests
- **Chose:** Two key tests.
  - An oracle test: a fake model that returns the true lap changes must reproduce the true target exactly.
  - A leak test: changing the real post-stop laps must not change any prediction.
- **Why:** The rollout has the most moving parts in the project. The oracle test proves the bookkeeping is right, and the leak test proves no future lap gets in.

### Rollout approximations
- In step 2, the predicted lap's sector times are split in the same proportions as the last real lap, and the gap to the car ahead is carried over.
- Both are guesses, and they're documented. They only affect the second predicted lap.

### No leave-one-race-out for sequence models
- **Why:** 22 folds × 4 configurations × 5 seeds of BPTT training would blow the time budget.
- Sequence models are compared on 2023 → 2024 only. Their earlier-phase numbers on that setup are the fair comparison.

### Results: D-001's bet didn't pay off (yet)
**Lap level, 2024 windows (MAE in seconds):**

| Model | All windows | First lap after a stop (position 5) |
|---|---:|---:|
| L0 next lap = last lap | 0.424 | 1.712 |
| L1 group median | **0.396** | **0.748** |
| Lap ridge | 0.403 | 0.811 |
| RNN | 0.398 | 0.788 |

**Event level, 2024 common set (paired differences, negative = better):**

| Model | MAE | vs B1 | vs Huber ridge | vs lap-ridge rollout |
|---|---:|---|---|---|
| Huber ridge (event) | 0.518 | −0.121 | — | — |
| B1 median | 0.639 | — | +0.121 | — |
| RNN rollout | 0.783 | **+0.144 [+0.088, +0.202]** | **+0.265 [+0.190, +0.343]** | −0.025 [−0.048, −0.002] |

- **The RNN rollout is worse than guessing the median,** and about 0.26 s worse than Huber ridge.
- **At the first lap after a stop, a median per compound beats both lap ridge and the RNN.** The 5-lap history added nothing there.
- **Recurrence does help a little:** the RNN beats lap ridge in the rollout by 0.025 s, and the interval just clears zero. So the problem isn't the RNN itself. It's how lap-level training feeds the event prediction.
- The model choice from Phase 11 survived Part 0: the MLP's best setting stayed at H = 16, weight decay 0.01 after extending the grid.
- Gradient checks passed (largest relative error 7.7e-8). 81 tests pass and the audit passes 10/10.

### Likely causes (tested in Phase 13)
- **Rebound windows are rare in training.** About 370 of 13,800 windows (≈ 2.7%) have a stop right before the target lap. Most of what the model learns is ordinary stint laps.
- **Huber with δ = 0.5 shrinks big drops.** The first lap after a stop is often 1–3 s faster. Huber treats those as outliers, so the model likely under-predicts the gain.
- **A single last lap is a noisy reference.** The event target compares against a 3-lap mean. The lap model compares against one lap, which carries about 0.33 s of noise by itself.
- **Errors compound.** Step 2 is fed the model's own lap-1 guess, so any step-1 bias doubles up.

### Phase 12 caveat
- The "with" and "without mandated races" rows were identical. 2024 has no mandated race, and the sequence models were trained on all 2023 windows in both settings.
- That's not a real no-Qatar check for sequence models. Phase 13 adds one for the final chosen model.

---

## Phase 13 (planned): Diagnose, fix fairly, then LSTM

### Diagnose before building more
- **Chose:** Before the LSTM, measure the rollout's bias, its step-1 and step-2 errors, and a teacher-forced step 2 (actual lap 1 fed in, labelled as a diagnostic only, never as a prediction).
- **Why:** An LSTM with the same training setup would likely fail the same way. The diagnostics tell us whether the problem is bias, compounding, or a weak first step.

### Pre-registered variants, chosen on 2023 only
- **Chose:** Exactly five RNN variants, written down before seeing any result:
  - V0: the Phase 12 setup
  - V1: MSE loss
  - V2: rebound windows weighted ×10
  - V3: a 3-lap mean as the reference
  - V4: all three changes together
- The winner is chosen by event MAE on the 2023 validation races, with a fixed order for breaking ties.
- **Why:** Trying fixes until one looks good on 2024 would turn 2024 into a training set, and every later 2024 number would be inflated. Fixing the list and the rule in advance keeps it honest, and reporting every variant's 2024 number shows nothing was hidden.
- **Rejected:** Open-ended tuning, and choosing by 2024 MAE.

### Event-level sequence check
- **Chose:** Also train an event-level sequence ridge and an event-level LSTM directly on stops, using the 5 pre-stop laps plus context.
- **Why:** This is D-001's original alternative. If a sequence model trained on events matches Huber ridge, the lap-level route was the wrong turn. If neither does, the pre-stop lap shape simply carries little information, which agrees with the probe at the very start of the project.

### Phase 13 first run (`773b504`): rejected at the gate
- **What went wrong:**
  - It was committed with 2 failing tests: the LSTM gradient check and the mean3 oracle test.
  - One results file was edited by hand: the `lap5_mae` column got the same Phase 12 value for all five variants.
  - Several parts were missing: step errors, the teacher-forced diagnostic, the event LSTM, the no-mandated retrain.
- **Why it was rejected:** A gradient bug means every LSTM number is meaningless. The chosen variant (V4) depends on the mean3 rollout whose oracle test failed. A hand-typed results value is fabrication, even if it was meant to be harmless. Accepting any of it would undermine every later claim in the project.
- **Chose:** Phase 13.1, which audits the test and result changes, fixes both bugs, deletes and regenerates all Phase 13 results from scripts, and re-runs every part. Two rules are added to `AGENTS.md`: never hand-edit results, and never commit with a failing test.

**Provisional numbers from the rejected run (2024 MAE, for comparison only):**

| Model | MAE | Note |
|---|---:|---|
| Huber ridge | 0.518 | unaffected, still the best |
| Event sequence ridge (E1) | 0.588 | probably valid; doesn't use the buggy code |
| RNN V3 (mean3 reference) | 0.658 | depends on the mean3 rollout, pending |
| RNN V4 (chosen on 2023 validation) | 0.683 | depends on the mean3 rollout, pending |
| LSTM V4 | 0.750 | gradient bug, invalid |
| RNN V0 (Phase 12 setup) | 0.802 | |

- **The bias pattern supports the under-prediction theory.** The L1 rollout over-predicts the gain (−0.39 s), while lap ridge (+0.44 s) and the RNN (+0.35 s) under-predict it. Stop windows are 2.66% of training (367 of 13,818).
- **E1 is a useful early signal.** Trained directly on stops, the raw pre-stop sequence scored worse than ridge's hand-built features (0.588 vs 0.518).
- **The rule worked as intended.** V4 won on 2023 validation, while V3 looked better on 2024. We keep V4 because the choice must come from 2023, not from the test season.

### Phase 13.1: fixed, re-run, accepted (`ae867df`)
- **Audit:** No test had been loosened. The two Phase 13 test files were new. The hand-filled `lap5_mae` value was confirmed, and every Phase 13 results file was deleted and regenerated from scripts.
- **mean3 rollout:** The bug was in the *test*, not the rollout. The oracle fixture used a 4-lap shifted history instead of 5. The rollout itself was correct, which is why the RNN V3 and V4 numbers are identical before and after.
- **LSTM gradients:** The worst errors before the fix were 1.2e-6 (`b_f`) and 1.0e-6 (`Wx_o`), just over the 1e-6 limit. After the backward-pass fix the worst is 9.9e-8 (`b_i`).
  - Errors that small can come from finite-difference precision as well as from a real bug, and the agent also adjusted the gradient fixture.
  - Phase 13.5's PyTorch check (gradients must match autograd to 1e-8) settles this independently.
- **Gate:** 85 tests pass, 0 fail. The audit passes 10/10.

### Phase 13 results (final)
**What went wrong in the rollout (RNN, 2024):**

| Diagnostic | Value |
|---|---:|
| Step-1 MAE (first lap after the out-lap) | 0.685 s |
| Step-2 MAE | 0.727 s |
| Step-1 signed error | +0.170 s (predicts too small a gain) |
| Step-2 signed error | +0.365 s (the bias doubles) |
| Step 2 fed the *real* lap 1 (diagnostic only) | 0.300 s |
| Share of rebound windows in training | 2.66% (367 of 13,818) |

- **The sequence models are good at "next lap given the last few laps" but bad at the jump onto fresh tyres.** Given the real first lap, step 2 is accurate (0.30 s). The error is created in step 1 and then compounds.
- **Using a 3-lap average as the reference helped most.** V3 brought the rollout from 0.802 to 0.658 s. Weighting the rebound windows (V2) helped a little. Switching to MSE (V1) made it worse.

**2024 ranking (common set, 441 stops):**

| Rank | Model | MAE (s) |
|---:|---|---:|
| 1 | Huber ridge | 0.518 |
| 2 | MLP | 0.552 |
| 3 | Event sequence ridge (E1) | 0.588 |
| 4 | Event LSTM (E2) | 0.622 |
| 5 | Median (B1) | 0.639 |
| 6 | RNN V3 rollout | 0.658 |
| 7 | RNN V4 rollout (chosen variant) | 0.683 |
| 8 | LSTM V4 rollout | 0.748 |
| 9 | RNN V0 rollout | 0.783–0.802 |
| 10 | LSTM V0 rollout | 0.809 |

- **No sequence model beats Huber ridge.** The best one, the event LSTM, is about 0.10 s behind.
- **Every lap-level rollout is still worse than guessing the median,** even after the fixes.
- **The LSTM didn't beat the simpler RNN.** With 5-lap histories its extra memory has nothing to work with.
- **Removing 2023 Qatar from training made V4 worse** (0.707 vs 0.683 s). More data beat cleaner data here.
- **The selection rule held.** V4 won on 2023 validation (0.615 vs 0.652), even though V3 looked better on 2024. We kept V4. Switching would have meant choosing on the test season.

**Honest conclusion:** At about 350 stops per season, ridge regression on hand-built features is the best model for this problem. The sequence models fail at exactly the moment the project cares about: the first lap on new tyres, which is rare in lap-level data. Trained directly on stops instead, the event LSTM beats the median but not ridge. The pre-stop lap shape carries little information beyond the features ridge already has, which agrees with the very first probe.

### Phase 13.5: Model X-Ray (`e906224`)
**The hand-written models match PyTorch exactly:**

| Comparison | Largest difference |
|---|---:|
| RNN hidden state / output / gradients | 4e-16 / 2e-18 / 6e-17 |
| LSTM hidden / cell / output / gradients | 3e-17 / 1e-16 / 2e-18 / 3e-17 |

- These are at the limit of float64 precision, so the NumPy RNN and LSTM compute exactly what PyTorch computes, forward and backward.
- That settles the Phase 13.1 gradient question for good: the fixed LSTM is correct.

**Six showcase stops (2024; seconds, negative = faster after the stop):**

| Stop | Actual | Median | Huber ridge | MLP | RNN | LSTM |
|---|---:|---:|---:|---:|---:|---:|
| Monaco SAR | −5.78 | −1.29 | −2.45 | −1.79 | −1.41 | −1.14 |
| Italian PER | +1.13 | −1.29 | −0.97 | −1.25 | −0.80 | −0.61 |
| Austrian STR | −1.47 | −1.29 | −0.98 | −1.22 | −0.98 | −0.80 |
| Miami GAS | −1.29 | −1.29 | −1.13 | −1.23 | −0.91 | −0.74 |
| Spanish TSU | −1.64 | −1.29 | −3.46 | −2.32 | −0.67 | −0.50 |
| Monaco ZHO | −4.11 | −1.29 | −4.56 | −2.83 | −0.80 | −0.56 |

- **Ridge reacts to the situation and the sequence models barely do.** On Monaco ZHO, ridge got close (−4.56 vs −4.11 actual), while the RNN and LSTM stayed near −0.6 to −0.8.
- **Ridge can over-react.** On Spanish TSU it predicted −3.46 against −1.64 actual.
- **The LSTM always predicts the smallest gain.** That's the under-prediction bias from Phase 13, visible stop by stop.

**Sensitivity (average change in predicted delta, seconds):**

| Change | Huber ridge | MLP | RNN | LSTM |
|---|---:|---:|---:|---:|
| Old tyres 10 laps older | −0.109 | −0.013 | −0.035 | −0.052 |
| New tyre switched to SOFT | −0.044 | −0.013 | +0.010 | +0.066 |
| Track 5 °C hotter | +0.049 | +0.009 | +0.026 | +0.021 |

- **Ridge behaves the way F1 logic says it should:** older tyres mean a bigger gain from fresh ones, and a softer new tyre means more gain.
- **The LSTM gets the SOFT direction backwards** (+0.066 means *less* gain), a sign it learned little about compounds from rare rebound windows.
- **The MLP's responses are tiny.** Heavy regularisation made it close to a constant.

**Three issues found in review, fixed in Phase 14 Part 0:**
1. The PyTorch difference values had been typed into the runner after being measured. They're correct, but they must be computed live.
2. The "last lap +0.5 s" sensitivity showed exactly 0 for ridge and the MLP, which is impossible, because that lap feeds several event features. The perturbation was never applied to their features.
3. Phase 13.5 retrained the models to inspect them, so we need proof they reproduce the scored Phase 13.1 predictions exactly.

---

## Phase 14 (planned): Saved models, blend test, freeze proposal

### D-007: save trained models
- **Chose:** Every candidate model is saved with weights, preprocessing statistics and a config (hyperparameters, features, seeds, training races, commit). A reload test must reproduce predictions to 1e-12.
- **Why:** Phase 13.5 had to retrain models just to look inside them. The backtest, the final test and the replay app should load exact models, not re-create them and hope they match.
- **Rejected:** Pickle (unsafe to load, tied to Python versions), and committing weights to git (they're rebuilt by script; the configs are tracked).

### A blend as the last fair chance for the sequence models
- **Chose:** Two blends, Huber ridge mixed with the event LSTM or with the RNN rollout.
  - The weight w comes from a fixed list {0, 0.1, 0.2, 0.3, 0.5}.
  - It's chosen on the last 5 races of 2023 using models trained on the other 2023 races, with ties going to the smaller weight.
- **Why:** The x-ray showed the sequence models err differently from ridge (too cautious vs sometimes too bold). Averaging models that make different mistakes can beat both. Choosing w on 2023 keeps 2024 honest.
- **Rejected:** Choosing w on 2024, and stacking (a second model trained on the first models' outputs), which is too much machinery for about 350 training stops.

### The headline rule, written before the results
- The blend becomes the headline only if its chosen w > 0 **and** it beats Huber ridge on 2023 validation by at least 0.01 s. Otherwise Huber ridge is the headline.
- The MLP, the event LSTM, the RNN rollout and the LSTM rollout are all carried into the 2025 and 2026 tests as comparisons, so the final write-up shows whether the ranking holds on new seasons and new regulations.
- **Nothing is frozen until you confirm the set in chat.**

## Phase 14: Saved models, blend test, freeze proposal (`1462d7f`)

### Part 0 fixes, and two real bugs found by checking
- **The PyTorch comparison now runs live** in `compare_with_torch()`. The largest difference is 2.2e-16.
- **"Last lap +0.5 s" now reaches ridge and the MLP.** It changes `previous_mean_pace` by exactly 0.5/3 s. Ridge predicts −0.103 s (more gain, which fits: a slower last lap means worn tyres) and the MLP −0.074 s. The RNN and LSTM barely move (+0.028 s).
- **Bug 1:** Phase 13.5 rebuilt Huber ridge with λ = 10 instead of the chosen λ = 100.
- **Bug 2:** Phase 13 wrote the rollout predictions in array order, not matched by event ID. After the fix, RNN V4 reads 0.672 s, not 0.683 s.
- **After both fixes,** every rebuilt model reproduces its scored predictions to under 1e-15, and every saved model reloads exactly (6.7e-16).
- **Lesson:** "Check that the rebuilt model is the same model" sounded like paperwork, and it found two real bugs. Always join predictions by ID, never by row order.

### Results: 2024, the authoritative comparison (441 stops, predictions joined by event ID)

| Model | MAE (s) | Within 0.5 s | Bias (s) | vs median (B1) | vs Huber ridge |
|---|---:|---:|---:|---|---|
| **Huber ridge** | **0.518** | **60.5%** | **+0.04** | −0.121 [−0.166, −0.077] | — |
| MLP | 0.552 | 57.4% | +0.09 | −0.087 [−0.119, −0.057] | +0.033 [+0.016, +0.052] |
| BL-E2 (w = 0.5) | 0.552 | 53.3% | +0.11 | −0.087 [−0.118, −0.058] | +0.034 [+0.017, +0.051] |
| BL-RNN (w = 0.5) | 0.563 | 54.9% | +0.21 | −0.076 [−0.109, −0.042] | +0.045 [+0.017, +0.075] |
| E1 event ridge | 0.588 | 53.7% | +0.17 | −0.051 [−0.126, +0.023] | +0.070 [+0.021, +0.123] |
| E2 event LSTM | 0.622 | 51.7% | +0.18 | **−0.017 [−0.031, −0.006]** | +0.103 [+0.067, +0.140] |
| B1 median | 0.639 | 51.0% | +0.22 | — | +0.121 |
| RNN V4 rollout | 0.672 | 46.7% | +0.37 | +0.033 [−0.009, +0.077] | +0.154 |
| LSTM V4 rollout | 0.748 | 42.6% | +0.53 | +0.109 [+0.049, +0.169] | +0.229 |

- **Huber ridge is the best model on every measure:** lowest error, most predictions within half a second, and almost no bias.
- **The event LSTM is the only sequence model that measurably beats the median,** by a small margin with the whole interval below zero.
- **Every blend makes ridge worse on 2024,** and the more LSTM or RNN is mixed in, the worse it gets.

### D-008: overriding the pre-registered headline rule
- **What happened:** The Phase 14 rule picked BL-RNN, because on 2023's last 5 races (about 80 stops) it beat ridge, 0.430 vs 0.482 s. The chosen weight was w = 0.5, the largest in the grid.
- **Why we overrode it:**
  - The rule was badly designed. It chose on about 80 stops when 441 stops of 2024 were available, and 2024 is the season the split manifest reserves for exactly this decision.
  - On 2024 the blend is clearly worse than ridge (+0.045 s, with the whole interval above zero).
  - A weight sitting at the edge of its grid, chosen on a small sample, is a classic sign of fitting noise.
- **Chose:** Huber ridge as the headline model. You decided this before any 2025 data was touched, and it's recorded here and in `PROJECT_CONTEXT.md` (D-008).
- **Why this is still honest:** The danger with changing a rule is choosing after seeing the *test* data. 2024 is the validation season, not the test. 2025 stays sealed, and both blends are still scored on it as comparisons. If the blend wins on 2025, the write-up will say so.
- **Rejected:**
  - Following the rule mechanically. It would make the headline a model we already know is worse on the larger, designated validation set.
  - Quietly changing the rule without recording it. That would hide a decision a reviewer has every right to see.
- **Lesson:** Pre-registering is good, but a rule needs to be checked against the project's own design. This one ignored 2024's role, and that's now visible in the log.

---

## Phase 15 (planned): Freeze model-v1, 2024 error analysis, train the backtest models

### The frozen set (10 models)
| Role | Models |
|---|---|
| Headline | Huber ridge |
| Reference | B1 median |
| Comparison | MLP, E1 event ridge, E2 event LSTM, RNN V4 rollout, LSTM V4 rollout, BL-E2, BL-RNN |

- All 10 are scored once on 2025. None of them can be re-chosen after that.
- The exp2 models are trained on 2023 + 2024 with the same settings (ridge keeps the same λ, no re-tuning), and they're saved *before* 2025 is opened.

### Why train the backtest models in Phase 15, not Phase 16
- **Chose:** Train and save the 2023 + 2024 models now, with a test proving the training code never opens 2025. Phase 16 then only loads them and scores 2025 once.
- **Why:** It separates *building the models* from *opening the test season*. No training decision can be influenced by 2025, and the git tag `model-v1` marks exactly what was frozen.

### Error analysis on 2024
- Permutation importance by feature group, and errors broken down by compound change, circuit, tyre age, pit lap and yellow flags.
- A calibration check (do predicted gains match actual gains, decile by decile?) and the 10 worst misses with plain explanations.
- **Why:** It explains *where* ridge fails, which is the most useful content for interviews and for the app, and it's allowed on 2024 because nothing is chosen from it any more.

### D-006 (planned): PyTorch as a reference only, plus a Model X-Ray phase
- **Chose:** The RNN and LSTM stay written by hand in NumPy. PyTorch comes in **only inside tests**: the same weights are loaded into `torch.nn.RNN` and `torch.nn.LSTM`, and outputs and gradients must match the NumPy versions (to 1e-10 forward, 1e-8 gradients).
- **Also:** A Phase 13.5 "Model X-Ray" that shows, on six real 2024 stops chosen by a fixed rule:
  - each model's prediction side by side
  - ridge's per-feature contributions
  - the RNN's hidden state lap by lap
  - the LSTM's gate activations
  - how each model reacts when tyre age, compound, temperature or the last lap changes
- **Why:** Your two goals for the project are to show how seconds matter in F1 strategy, and to learn deep learning properly.
  - Hand-written models prove you understand the maths.
  - Matching PyTorch to ten decimal places proves the code is right, and shows you can work with an industry framework.
  - The x-ray makes the difference between linear, nonlinear and recurrent models something you can *see*, which is far easier to explain in an interview than a table of errors.
- **Rejected:**
  - Rewriting the models in PyTorch. It would drop the from-scratch learning, which is the point.
  - Hand-picking showcase stops. They could be picked to flatter a model; a fixed rule can't.

### What counts as success now
- A sequence model "works" only if its paired difference against **Huber ridge** on 2024 has an interval entirely below zero.
- If none does, the honest conclusion is that ridge on hand-made features is the best model for this problem at this data size. The write-up then explains why. That's a legitimate result.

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

- Does the LSTM rollout beat 0.585 s by more than the CI width on 2024?
- Does the circuit prior help once 2024 is in the training data (2025 backtest)?
- How much does the 2026 regulation change (narrower tyres, active aero) move the target itself?

### D-009: Exp2 preprocessing and early stopping (2026-12-15)
- **Chose:** Preprocessing statistics are fit on all exp2 training rows (2023 + 2024), never on 2025. Phase 15 first fit them on 2023 only, reading "no cross-season preprocessing" as forbidding pooled training seasons. That rule exists to stop evaluation leakage, and pooling two training seasons doesn't leak anything.
- **Rejected:** A 2023-only fit, because it scales 2024 training rows with another season's statistics and is inconsistent with B1's pooled median.
- **Early stopping:** Early stopping uses a race-disjoint holdout of the last five 2024 races (United States, Mexico City, Las Vegas, Qatar, Abu Dhabi); preprocessors for early-stopped models are fit on the remaining training rows only, so the stopping races never inform scaling.
- `model-v1` is kept as a historical tag; `model-v1.1` is the freeze used for the 2025 backtest.

### D-010: Nine-model frozen set (2026-12-15)
- **Chose:** The frozen set is exactly the nine models listed in the Phase 15 role table: Huber ridge, B1 median, MLP, E1 event ridge, E2 event LSTM, RNN V4 rollout, LSTM V4 rollout, BL-E2 and BL-RNN.
- **Reason:** The Phase 15 prompt's count of ten was incorrect; no model was added to fill the count.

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

## D-016: After the backtest, 2025 is for explanation only

**Decision.** From `backtest-2025` on, the committed 2025 predictions file may be read and analysed to explain the results: error breakdowns, prediction spread, model agreement, example stops. No model is retrained, retuned, re-selected, reweighted or added because of anything seen in 2025. The headline model, the frozen weights and the official verdict are final for 2025.

**Why.** 2025 was used once, as a test. If its results feed back into model choices, the 2025 number stops being an honest estimate of performance on unseen data and becomes another tuning score. Explaining a result is fine; acting on it with 2025 as the judge is not.

**What this means for new ideas.** Any improvement suggested by the 2025 analysis (for example, a better sequence model) has to be developed on 2023/2024 and tested on data that hasn't been seen yet, which means 2026.

**Alternatives not chosen.**
- *Allow small fixes on 2025 and re-report:* every fix would quietly turn the test set into a dev set.
- *Don't analyse 2025 at all beyond the official metrics:* safe, but throws away the most useful evidence about why models behaved as they did.

## D-017: The 2026 season stays sealed through Phase 17

**Decision.** The 2026 holdout is not opened, listed or loaded in Phase 17. A 2026 evaluation, if it happens, is a separate Phase 18 with its own pre-registration commit and tag before any 2026 file is touched, using the same frozen `model-v1.1` models and the same scoring code.

**Why.** 2026 is the only remaining unseen season, so it's the only way to test any idea that comes out of the 2025 analysis. It also brings new car, power unit and tyre rules, which makes it a test of how a model trained on 2023–24 copes with a different kind of F1. That's a separate question from "did the model work", and it deserves its own pre-registered phase instead of being mixed into the write-up.

**Alternatives not chosen.**
- *Score 2026 now alongside 2025:* mixes two different questions (same-era generalisation and regulation-change robustness) and removes the last unseen season before any new idea can use it.
- *Never use 2026:* leaves the project without any way to test changes suggested by the 2025 results.

## D-018: The learning curve uses development data only

**Decision.** The Phase 17 learning curve trains Huber ridge, MLP, E2 and RNN V4 on nested, race-level subsets (25/50/75/100%) of the 2023 training races and evaluates on 2024 only. LSTM V4 is left out because of run time. Nothing from the learning curve is saved as a model.

**Why.** The 2025 result raises the question "would the sequence models have done better with more data?" Answering it on 2023 → 2024 keeps 2025 untouched (D-016) and uses the same setup the models were developed under. Sampling whole races avoids leaking information between related stops. Nested subsets make the curve show the effect of adding data, not the luck of which races were drawn.

**Alternatives not chosen.**
- *Learning curve evaluated on 2025:* would make 2025 a development set.
- *Event-level sampling:* stops from the same race would end up split across fractions, which flatters small training sets.
- *Include LSTM V4:* about 2.5 minutes per fit on full data, times seeds and fractions, for a model that performs almost the same as RNN V4. Not worth the run time here.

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

## D-027: The app shows committed results through a small, checked data bundle

**Decision.** The replay app reads only `app/data/`, a bundle built by `app/build_app_data.py` from the committed prediction files (hash-checked) and, for the evaluated stops only, their features and lap times from `data/processed/` for 2024, 2025 and 2026. The what-if tab also loads the frozen `model-v2` Huber ridge weights. Nothing is retrained, re-scored or fit. The bundle script stops if any prediction differs from the committed file or any summary number differs from `reports/final_results.md`.

**Why.** A public app must not become a second, slightly different source of results. Building it from the committed, hashed files, and checking every number against the final report, keeps the app and the record identical. A small bundle also means the deployed app needs no raw data, no holdout folder and no pipeline.

**Why reading 2026 processed files is allowed here.** The 2026 test is finished (`final-2026`). Showing a stop's lap times and tyre details next to its committed prediction is display, not evaluation or fitting, the same as the 2025 context reads approved in Phase 17.

**Alternatives not chosen.**
- *Run the pipeline and models live in the app:* slow, needs the full data, and could drift from the recorded results.
- *Commit all processed data:* tens of MB, most of it unused, and not needed to tell the story.

## D-028: Streamlit, Plotly and Streamlit Community Cloud

**Decision.** The app is built with Streamlit, with Plotly charts, and deployed on Streamlit Community Cloud from the project's GitHub repo.

**Why.**
- Streamlit was the replay-app choice in the original plan, the owner already uses it, and it turns Python straight into a web page without a separate front end.
- Plotly gives hover, zoom and full styling control, which the F1 timing-screen look needs.
- Community Cloud deploys straight from GitHub for free and gives one public link for a resume.

**Alternatives not chosen.**
- *Next.js or React front end:* nicer control, but days more work and a second codebase. It can come later for a portfolio site.
- *Altair (built into Streamlit):* no extra dependency, but harder to style to the timing-screen look.
- *Hugging Face Spaces:* also free. Community Cloud is simpler for a Streamlit app living in a GitHub repo.
- *Matplotlib images:* static. A replay app is about exploring stops interactively.

## D-029: F1-inspired design, not F1-branded

**Decision.** The look borrows the language of an F1 pit wall and TV graphics: a dark carbon background, a racing-red accent, tyre compound colours, a timing-tower leaderboard, purple/green/yellow accuracy colours, kerb-stripe dividers and a checkered-flag motif. It uses no Formula 1 logo, wordmark or official font, no team logos, and no driver or car photos. Team colours appear only as plain colour stripes. A footer says the project is unofficial and credits TracingInsights for the data.

**Why.** The theme makes the app instantly readable to anyone who has watched a race, which is the point: tyre colours and a timing tower need no explanation. Avoiding official marks and photos keeps a public fan project clear of trademark and image-rights problems, and keeps it from looking like an official product.

**Alternatives not chosen.**
- *Default Streamlit styling:* works, but looks like every other student dashboard.
- *Using official logos, fonts or photos:* more authentic, but not ours to use.

## D-030: Dependency pins corrected to the environment that produced the results

**Decision.** requirements.txt pinned NumPy 2.5.5 and pandas 3.1.2, but every committed model and prediction file was produced with NumPy 2.5.2 and pandas 3.0.5 (system Python 3.12). Under the pinned versions, two exact-reproduction tests differed by up to 1.8e-15, which is floating-point noise from library internals, not a change in data or models. The pins now match the environment that produced the results, so a clean install reproduces them exactly.

**Why.** Reproducibility means matching the environment that made the record, not a newer one. Loosening the exact tests would hide real changes in future.

**Alternatives not chosen.** Keeping the wrong pins and relaxing the tests. Re-running models under the newer versions (that would create new results).
