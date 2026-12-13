# REBOUND — Phase 04R: Lap Quality Layer and Extraction Refactor

Paste everything below this line into Antigravity. One phase only.

---

Continue the REBOUND project. Before changing anything, read `README.md`, `docs/PROJECT_CONTEXT.md`, `docs/PROGRESS.md`, `reports/data_dictionary.md`, `reports/normalization_report.md` and `reports/event_extraction_report.md`.

## Why this phase exists

Phase 04 (data cleaning) was skipped. All lap validity rules currently live inside `src/data/extract_events.py`. The next phases need the same rules again (sequence building, lap-level datasets), and copying them would let the definitions drift apart. This phase moves every lap-level rule into one module, makes the extractor consume it, and fixes three known weak spots.

Also record this design decision in `docs/PROJECT_CONTEXT.md` under a new heading "Design decisions":

> D-001 (2026-12-12): The recurrent models (RNN/LSTM) will be trained on lap-level stint sequences (every clean racing lap, predicting the next lap), not only on the ~800 pit-stop events. The REBOUND pit-stop events remain the headline evaluation target: the sequence model's prediction for the two laps after the out-lap is scored against `target_pace_delta`. Reason: a 2023 probe showed a constant baseline reaches ~0.585 s leave-one-race-out MAE on 380 events, and the pre-pit 3-lap shape adds almost nothing, so an event-only LSTM has too little data and too little sequential signal.

## Scope rules (unchanged from earlier phases)

- 2023 and 2024: full processing and reporting.
- 2025: generate files structurally, do not report target statistics.
- 2026: do not read, load or process anything under `data/holdout/`.
- No models, no training, no baselines. That is the student's job.
- Never modify `data/raw/`.

## Task 1 — `src/data/clean.py`: one canonical lap table per season

Input: `data/interim/normalized_laps_<season>.csv` plus the normalized weather and race-control tables.
Output: `data/processed/canonical_laps_<season>.csv` (2023, 2024, 2025).

Keep every row from the interim table. Add flags, never drop rows. Required added columns:

| Column | Definition |
|---|---|
| `is_pit_in_lap` | `pit_in_time` present |
| `is_pit_out_lap` | `pit_out_time` present |
| `stint_lap_index` | 1 on the first lap of a stint (the out-lap, or lap 1), then 2, 3, ... Restart counting on every stint change |
| `track_status_raw` | original concatenated status string |
| `has_sc_or_vsc` | status contains 4, 6 or 7 |
| `has_yellow` | status contains 2 |
| `has_red` | status contains 5 |
| `rainfall_asof` | rainfall from the backward as-of weather join when reliable alignment exists; otherwise the season-level fallback described below |
| `rainfall_source` | `"asof_weather"`, `"prejoined_lap"`, or `"unknown"`; missing rainfall must never be treated as dry |
| `track_temp_asof`, `air_temp_asof`, `humidity_asof` | same as-of join |
| `gap_ahead_on_track_s` | `lap_end_time` minus the latest `lap_end_time` of any other driver in the same race that is strictly earlier. This includes lapped cars on purpose: it measures who is physically in front at the line. Never use cars that cross later |
| `is_clean_racing_lap` | lap time present and > 0, not deleted, `timing_is_accurate` true, not FastF1-generated, not a pit-in or pit-out lap, lap number > 1, status exactly "1", `rainfall_asof` not true, compound in SOFT/MEDIUM/HARD |
| `clean_fail_reason` | first rule that failed, empty when clean |

Verify the timestamp semantics of the weather table before joining (session-relative seconds vs UTC). If 2025 weather lacks a usable time reference (`weather_utc` is NaN there), check whether a session-relative time exists and use that.

Rainfall handling:

- If reliable session-relative alignment exists, use the separate weather table for `rainfall_asof` and set `rainfall_source` to `"asof_weather"` when a rainfall value is matched.
- Only if no reliable alignment exists for a season, fall back to the pre-joined lap rainfall for that season and set `rainfall_source` to `"prejoined_lap"`. Report how many pre-joined weather samples occur after `lap_end_time`.
- If neither source provides rainfall for a lap, set `rainfall_source` to `"unknown"`, set `is_clean_racing_lap=False`, and set `clean_fail_reason="rainfall_unknown"`. Missing rainfall must never be treated as dry.
- If no reliable weather alignment exists, leave the non-rainfall as-of weather columns (`track_temp_asof`, `air_temp_asof`, `humidity_asof`) missing; do not substitute pre-joined values for them.

Race length: do not take it from the maximum lap number in the data, because red-flag shortened races make that future information. Build `configs/race_distance.json` with the scheduled lap count per race from a verifiable source (session metadata in the raw files if present). If it cannot be verified, leave it out and say so.

Write `reports/data_quality_report.md` with: rows in/out per season (must be equal), counts per `clean_fail_reason`, missing-value percentages per column per season, and number of clean racing laps per season.
Also report `rainfall_source` counts per season.

## Task 2 — refactor `src/data/extract_events.py`

Make the extractor read `canonical_laps_<season>.csv` and use its flags instead of its own private checks (`classify_track_status_issue`, `is_valid_racing_lap`, inline rainfall checks). Keep the event logic itself (pit pairing, tyre-swap verification, pre-cutoff eligibility vs post-cutoff evaluability) the same.

Hard regression check: after the refactor, 2023 must still give 962 candidates / 833 verified swaps / 418 eligible / 380 evaluable, and 2024 must give 865 / 775 / 481 / 454. If the as-of rainfall change moves any count, list every event that changed with the reason. Any other change in counts is a bug until explained.

Add these as-of columns to the event table (input features, all known at end of the out-lap):

- `gap_ahead_at_outlap_s` — from the out-lap row.
- `stint_best_clean_lap` — fastest clean racing lap of the old stint, using only laps before the pit-in lap.
- `stint_loss_s` — `previous_mean_pace - stint_best_clean_lap`.
- `old_stint_clean_laps` — count of clean laps in the old stint before the pit-in lap.
- `race_ctx_n`, `race_ctx_median_delta` — number and median `target_pace_delta` of other events in the same race whose `future_lap_2` ended strictly before this event's `prediction_session_time`. Add a test with a synthetic race proving that a stop whose second post-stop lap finishes after the prediction time is excluded.

Place them in the input-feature block of `EVENT_COLUMNS`, before the future/target columns.

## Task 3 — three audits (report only, do not change rules)

Write `reports/rule_audit.md`:

1. Unverified tyre changes. 2023 has 78, 2024 has 49. Classify each by matching `rcm.json` messages around the pit lap: drive-through penalty, stop-go penalty, red-flag pit entry, other. List the "other" ones individually with lap and driver.
2. Yellow-flag strictness. Count events rejected only because a single lap in the 5-lap window (3 pre + in + out) contained code 2 and nothing else was wrong. Report counts per season.
3. Weather timing. Count events where the old rainfall check (pre-joined lap weather) and the new `rainfall_asof` disagree.

## Task 4 — lap-level coverage numbers for the next phase

In `reports/data_quality_report.md`, report for 2023 and 2024 only: the number of clean racing laps that have at least 5 immediately preceding clean racing laps in the same stint, per season. A quick probe on 2023 found about 12,300. If your number differs a lot, explain the difference in definitions.

## Tests

Add `tests/test_clean.py` covering: rows in == rows out, `stint_lap_index` resets on stint change, status parsing for "1", "12", "124", "4", "671", as-of weather join never picks a later sample, `gap_ahead_on_track_s` never uses a later crossing, `is_clean_racing_lap` false for pit laps and lap 1, and the race-context exclusion rule. Run the full suite and report pass/fail/skip counts. Do not weaken existing tests.

## Deliverables

- `src/data/clean.py`, refactored `src/data/extract_events.py`
- `data/processed/canonical_laps_2023.csv`, `_2024.csv`, `_2025.csv`
- regenerated `rebound_events_*.csv`, `rejected_events.csv`, `event_provenance.csv`
- `configs/race_distance.json` (or a documented reason it is missing)
- `reports/data_quality_report.md`, `reports/rule_audit.md`
- `tests/test_clean.py`, updated tests for extraction
- updated `docs/PROGRESS.md` and the D-001 entry in `docs/PROJECT_CONTEXT.md`

Execute everything and paste real outputs. Stop after this phase. Do not start EDA or feature engineering.
