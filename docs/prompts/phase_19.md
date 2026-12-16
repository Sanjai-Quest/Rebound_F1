# Phase 19: REBOUND Pit Wall, a deployable F1-style replay app

## Goal

Turn the finished project into one link anyone can open: a Streamlit app, deployed on Streamlit Community Cloud, that lets a non-technical person pick a real pit stop, see what every model predicted, and see what actually happened. It should look like an F1 pit-wall timing screen and explain itself in plain words.

The app **shows** results; it never changes them. Every number comes from files already committed and hash-checked.

## Hard rules

- No model is retrained, retuned or re-scored. No file under `models/`, `results/` or `data/holdout/` is modified.
- The app reads only the small data bundle built in Step 1 and the frozen `models/final/HuberRidge` weights (what-if tab only).
- The bundle script verifies the SHA-256 of every prediction file it reads and stops on a mismatch.
- Authorised reads for the bundle (D-027): the committed prediction files for 2024, 2025 and 2026; `data/processed/rebound_features_{2024,2025,2026}.csv`; and `data/processed/canonical_laps_{2024,2025,2026}.csv`, for the evaluated stops only, for display. Nothing is fit on any of it.
- Design rules (D-029): F1-inspired, not F1-branded. No Formula 1 logo, wordmark or official font, no team logos, no driver or car photos. A footer line: "Unofficial fan project. Not affiliated with Formula 1, the FIA or any team. Timing data: TracingInsights (MIT / Apache-2.0)."
- All on-screen text: plain words, short sentences, numbers with units ("s per lap"), no marketing language.
- Stage files by name. Never `git add -A`.

## Step 1: Build the app data bundle

Write `app/build_app_data.py`. It reads the authorised files and writes small, committed files to `app/data/`:

- `stops.csv`: one row per evaluated stop across 2024 (441), 2025 (375) and 2026 (254): season, race_id, a readable race name ("Belgian Grand Prix"), driver code, team, pit-in lap, old compound, new compound, old tyre age, actual target, every model's prediction for that season's model set (2024: Setup B, 2025: model-v1.1, 2026: model-v2), and the absolute error of each.
- `laps.csv`: for those stops only, the driver's lap times from 8 laps before pit-in to the second target lap, with lap number, lap time, compound, and a role label (`history`, `pre_window`, `in_lap`, `out_lap`, `target`).
- `summary.json`: per season, per model, MAE and the share of stops within 0.25, 0.5 and 1.0 s per lap, plus the official Huber vs B1 result and CI as stated in `reports/final_results.md` (copy the reported values; don't recompute the CI).
- `featured.json`: four featured stops per test season, chosen by fixed rules on that season's committed predictions:
  - "Spot on": the stop where Huber's absolute error is smallest among stops with |actual| ≥ 2.0 s per lap.
  - "Big miss": the stop with Huber's largest absolute error.
  - "Where the LSTM fails": the largest |Huber − LSTM V4| disagreement.
  - "A typical stop": the stop where Huber's error is closest to its median error.

Checks inside the script, all of which stop it on failure: prediction hashes match; row counts are exactly 441 / 375 / 254; every prediction value in `stops.csv` equals the committed file to < 1e-12; every summary MAE matches `reports/final_results.md` to 3 decimals.

Report the total size of `app/data/`. It must stay under 5 MB (gzip the CSVs if needed).

## Step 2: The app

Entry point: `app/streamlit_app.py`. Use Streamlit's multipage navigation and Plotly for charts. Cache data loading with `st.cache_data` and model loading with `st.cache_resource`. Add the repo root to `sys.path` so `src/` imports work on Streamlit Cloud.

### Visual design (the F1 pit-wall look)

- **Theme**, in `app/.streamlit/config.toml` plus one CSS block: carbon-dark background (#0F0F14 with a subtle carbon-weave pattern), panels slightly lighter (#1A1A22), main accent racing red (#FF1E1E), text off-white (#F2F2F2), muted grey (#8A8A99).
- **Font:** Titillium Web (open licence) loaded from Google Fonts, with a system sans-serif fallback. Big numbers in a tight, bold, timing-screen style with tabular figures.
- **Tyre compounds:** always shown as coloured rings, SOFT red (#FF3333), MEDIUM yellow (#FFD12E), HARD white (#F0F0F0), with the letter inside (S/M/H).
- **Accuracy colours**, borrowing the timing-screen convention: purple (#B138DD) within 0.25 s per lap, green (#00D26A) within 0.5, yellow (#FFD12E) within 1.0, red (#FF1E1E) beyond. Use them on every error badge, with a small legend.
- **Timing-tower component:** a vertical ranked list, like the TV leaderboard. Position number, a coloured left stripe, model name, value, and an accuracy badge. Use it for model rankings everywhere.
- **Details:** red-and-white kerb-stripe dividers between sections, and a checkered-flag motif in the page header. Use CSS only, no image files of real F1 assets.
- **Team colours:** an optional thin stripe beside a driver code, from a small config `app/team_colors.json` keyed by the team name in the data. Use plain hex colours only, never logos.
- **Responsive:** it must stay readable at 390 px wide (phone). Check the main pages in a narrow window.

### Pages

1. **Pit Wall (home)**
   - One sentence on what REBOUND does: "After a pit stop, how much faster will the driver be on fresh tyres? REBOUND predicts it the moment the car finishes its out-lap."
   - Three big stat cards for the 2026 final test: "63% of stops predicted within 0.5 s per lap", "0.15 s per lap better than guessing the usual gain", "254 stops, 23 races, never seen in training". Read these values from `summary.json`; don't hard-code them.
   - "How to read this": a small drawn explainer (Plotly or SVG) showing laps before the stop, the pit stop, and two laps after, with the gap labelled "pace change". Explain that negative means faster.
   - Three buttons that jump into featured stops on the Replay page.

2. **Replay a stop**
   - Pickers: season → race → driver and stop. Default to the 2026 "Spot on" stop. Featured-stop chips above the pickers.
   - **Stop card:** race, driver (with team stripe), pit lap, tyre change as two compound rings with an arrow, old tyre age.
   - **Lap chart:** lap times before and after. In-lap and out-lap greyed and labelled "pit lane", the three reference laps highlighted, the two target laps highlighted. A dashed line shows the pre-stop average. A solid line shows the actual post-stop average, and one marker per model shows each model's predicted post-stop average (pre-stop average + prediction). Hover shows the exact numbers.
   - **Model timing tower:** the nine models ranked by error on this stop, with accuracy badges, and "ACTUAL" pinned at the top.
   - **One plain sentence, generated from the data:** "Huber ridge expected ALO to be 5.03 s per lap faster on fresh tyres. He was 4.84 s faster, so it was 0.18 s off. The LSTM expected 1.12 s." Write the code once for any stop.

3. **Season results**
   - Season switch: 2024 (validation), 2025 (first test), 2026 (final test).
   - A timing tower of the nine models by MAE.
   - "How often was each model close?": stacked bars of purple, green, yellow and red shares per model.
   - Per-race average error for Huber ridge and B1, as a horizontal bar chart with race names.
   - Under each chart, a caption saying in one sentence what it shows.

4. **Try it yourself (what-if)**
   - Pick any 2026 stop. The app loads the frozen `model-v2` Huber ridge (`models/final/HuberRidge`) and shows its prediction.
   - Sliders: old tyre age (±20 laps around the real value), new compound (S/M/H, updating every related feature consistently: ordinal, one-hots, compound step, same-compound flag), and track temperature (±10 °C).
   - Show the new prediction next to the original, and a small bar chart of the five features that moved this prediction most, using ridge contribution = weight × standardised value, in plain names ("Old tyre age", "Pace on old tyres").
   - Banner: "This is the real frozen model reacting to a made-up change. It doesn't change any result."
   - **Gate:** with sliders at their real values, the app's prediction must equal the committed 2026 `v2_huber_ridge` value for that stop to < 1e-9. Test this for every 2026 stop.

5. **How we know it's real**
   - Tell the testing story as a race weekend, with a drawn horizontal timeline:
     - Practice: train on 2023.
     - Qualifying: choose models on 2024.
     - Parc fermé: freeze and hash (`model-v1.1`).
     - Race 1: 2025, scored once (`prereg-2025`, `backtest-2025`).
     - Parc fermé: retrain on 2023–2025 (`model-v2`).
     - Race 2: 2026, new car rules, scored once (`prereg-2026`, `final-2026`).
   - Each step links to its tag on GitHub (`https://github.com/Sanjai-Quest/Rebound_F1/tree/<tag>`).
   - Three short bullets: rules written before each test; predictions committed before scores; the scorer refuses to run twice.

6. **Why the LSTM lost**
   - One chart: the spread of predictions for Huber ridge, LSTM V4 and the actual values, for 2025 and 2026 (box or strip plot).
   - Three plain sentences: the sequence models mostly predicted the average; what they varied barely followed reality; more data helped the simple models, not the sequence ones. Use numbers from `reports/final_results.md`.

### Words for everyone

- A small "?" help popover next to every technical word, with a one-line plain definition: MAE ("the average miss, in seconds per lap"), baseline ("always guessing the usual gain"), Huber ridge ("a linear model that weighs 38 facts about the stop"), LSTM ("a neural network that reads laps in order"), out-lap, compound.
- Models get friendly display names with the technical name underneath, e.g. "Huber ridge (the winner)" and "Baseline (always guess the usual)".

## Step 3: Deployment setup

- `app/requirements.txt` with exactly what the app needs (streamlit, plotly, numpy, pandas), pinned. Use the project's numpy and pandas versions, if Streamlit and Plotly support them. Check that Streamlit Community Cloud's current docs say a requirements file next to the entry point is used. If they don't, put the app's needs where the docs say.
- `app/.streamlit/config.toml` for the theme.
- Confirm that the app runs with only `app/`, `src/`, `models/final/HuberRidge/` and `configs/` present: no `data/processed`, `data/raw` or `data/holdout`. Test this in a fresh virtual environment, from a clean clone in a temp directory.
- `app/README.md`: how to run locally (`streamlit run app/streamlit_app.py`) and the exact Community Cloud deploy steps (repo, branch `main`, entry point `app/streamlit_app.py`, Python 3.12 under Advanced settings).

## Step 4: Tests and gate

- Tests: bundle checks (Step 1); Streamlit `AppTest` smoke tests that render every page without exceptions; the what-if reproduction gate for all 254 stops; the featured-stop rules are deterministic; the app never reads `data/holdout/`, `data/raw/` or `data/processed/` at runtime.
- `pytest -q` passes in full; `python src/validation/audit.py` gives 10/10.
- Take screenshots of each page (Playwright or Streamlit's own tooling) into `app/screenshots/`, at desktop and phone widths.
- Append D-027 to D-029 from `docs/prompts/phase_19_decisions.md` verbatim to `docs/DECISIONS.md`.
- Add a "Live demo" section near the top of the root README with a placeholder link `TBD after deploy` and two screenshots.
- Update `docs/PROGRESS.md`.
- Commit by name: `Phase 19: REBOUND Pit Wall replay app`. Push. Tag `app-v1`.

## Final report

- `app/data/` size and the Step 1 check results.
- Screenshots list.
- Test count, audit result, commit hash, tag.
- The exact deploy steps for me, and anything I must click or choose on Streamlit Community Cloud.
