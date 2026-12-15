# Phase 16 Step 1: Reference-pace check

This check uses only 2023 and 2024 canonical laps and event tables. The frozen feature and target reference is the mean of the three consecutive pre-pit laps, at pit-in laps `pit_in_lap - 3`, `pit_in_lap - 2`, and `pit_in_lap - 1`.

## Code path

- [`extract_events.py`](../src/data/extract_events.py), `_evaluate_candidate_event` (lines 251–271): selects those three pre-pit rows and reads their lap times.
- The same function (lines 293–310) checks prediction eligibility before assigning `previous_mean_pace`; eligible events use the mean of all three pre-pit times.
- `_check_prediction_eligibility` (lines 496–589) validates pre-pit status, pit markers, same-stint membership, rainfall, and canonical lap timing. `_canonical_lap_timing_issue` (lines 460–466) rejects laps not marked clean.
- `_check_target_evaluability` (lines 592 onward) validates the two post-out-lap target laps. `_evaluate_candidate_event` (lines 331–334) then computes `target_pace_delta = future_mean_pace - previous_mean_pace`. Thus the target uses the same three-lap baseline as the `previous_mean_pace` feature.
- [`build_features.py`](../src/data/build_features.py), `recompute_event_pace_features` (lines 280–328) recomputes `previous_mean_pace` from the three stored pre-pit times. `build_event_features` (lines 360–378, 432) constructs the old-stint clean-lap set separately and writes the feature.
- [`clean.py`](../src/data/clean.py), `classify_track_status_issue` (lines 59–77) and `_clean_failure` (lines 203–235) define track-status and clean-lap exclusions. The extractor applies the clean-lap timing check to all three pre-pit rows.

## Lap-type treatment

| Lap type | Three-lap feature/target reference | `old_stint_clean_laps` |
|---|---|---|
| Lap 1 | Rejected as an invalid pre-pit lap (`lap_1`). | Excluded by `_clean_failure`. |
| In-lap | The reference ends at `pit_in_lap - 1`; pre-pit pit markers are also rejected. | Excluded because only laps strictly before pit-in are selected; cleanliness also rejects pit-in laps. |
| Out-lap | Not in the pre-pit window; pre-pit pit markers are rejected. | Excluded by the same-stint, pre-pit filter and cleanliness check. |
| SC/VSC | Rejected as a non-green pre-pit window. | Excluded because track status must be green (`1`). |
| Red flag | Rejected as a non-green pre-pit window. | Excluded because track status must be green (`1`). |
| Yellow flag | Rejected in pre-pit rows as a non-green window. A yellow-only exception exists for pit-in/out rows, not for the pre-pit reference. | Excluded because track status must be green (`1`). |
| First lap after SC/VSC/red ends | Not explicitly excluded if its recorded status is green; counts are reported below. | May be included if otherwise clean; counts are reported below. |
| Inaccurate or deleted lap | Rejected by the canonical clean-lap timing check. | Excluded by `_clean_failure`. |

`old_stint_clean_laps` is a clean-lap count and source for old-stint summaries such as `stint_best_clean_lap`; it is not the target's reference mean. Its filter also excludes generated laps, unknown/wet rainfall, and non-dry compounds.

## Monaco 2024 references

- BOT, pit-in lap 15: reference laps 12 (`81.328 s`), 13 (`81.540 s`), and 14 (`81.221 s`). Mean: **81.363 s**.
- SAR, pit-in lap 57: reference laps 54 (`82.289 s`), 55 (`80.342 s`), and 56 (`81.474 s`). Mean: **81.36833333333334 s**.

Each listed lap is marked clean with track status `1`. The previously noted SC/VSC lap 2 and SAR yellow lap 51 are not in either three-lap reference; neither is included in the old-stint clean-lap lists.

## 2023/2024 population counts and reference sensitivity

The check covered all **928 prediction-eligible events** (433 from 2023 and 495 from 2024). The common, target-evaluable subset contains **790 events** (349 from 2023 and 441 from 2024).

| Reference population | Events with any in-lap, out-lap, lap 1, SC/VSC, or red-flag lap | Yellow laps | Restart laps |
|---|---:|---:|---:|
| Three-lap reference, all eligible events (n=928) | 0 | 0 | 5 |
| Three-lap reference, common target-evaluable events (n=790) | 0 | 0 | 0 |
| Old-stint clean-lap memberships, all eligible events | 0 | 0 | 176 |

For the three-lap reference, recomputing after removing any in-lap, out-lap, lap 1, SC/VSC, or red-flag laps removed no laps. Across all eligible events, the mean absolute difference from the stored reference was **2.7104755221883134e-15 s** and the maximum was **1.4210854715202004e-14 s** (floating-point representation only). On the 790 common target-evaluable events, the mean absolute difference was **2.5183793166180766e-15 s** and the maximum was **1.4210854715202004e-14 s**.

Yellow and restart figures are counts only. Restart means a green-status lap immediately following a lap marked SC/VSC or red in that driver's canonical lap sequence. Restart laps are not a Step 1 stop condition; no prohibited lap type enters either reference.

## Gate

**Step 1 passes.** No in-lap, out-lap, lap 1, SC/VSC, or red-flag lap enters the three-lap feature reference or the target's baseline reference in the checked 2023/2024 populations. No feature, target, or model changes were made.
