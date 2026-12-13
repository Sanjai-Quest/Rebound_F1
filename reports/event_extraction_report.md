# REBOUND Phase 05 — Pit-Stop Event Extraction & Target Construction Report

**Execution Date:** 2026-12-12  
**Pipeline:** [extract_events.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/src/data/extract_events.py)  
**Summary Manifest:** [event_extraction_summary.json](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/manifests/event_extraction_summary.json)  
**Automated Tests:** [test_extract_events.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/tests/test_extract_events.py) (`18/18` in the original Phase 05 baseline; the current full suite result is in Section 6)
**Phase Note:** Phase 04 (`reports/data_quality.md`) was not executed prior to Phase 05, so `extract_events.py` ingests `data/interim/normalized_laps_<season>.csv` directly and performs all data-quality, track-status, timing-accuracy, and weather checks inline.

---

## 1. Pipeline Architecture & Anti-Leakage Separation

1. **Pre-Cutoff Prediction Eligibility (`prediction_eligible`):** Evaluated strictly on information available at or before `prediction_timestamp` (end of `pit_out_lap`: `lap_start_utc + (lap_end_time - lap_start_time)`):
   - Consecutive `pit_in_lap` -> `pit_out_lap` pair (`pit_out_lap == pit_in_lap + 1`) with `new_stint_number == old_stint_number + 1`.
   - Verified tyre replacement: `(new_compound != old_compound)` OR `(new_tyre_fresh == True)` OR `(replacement_tyre_age != old_tyre_age + 1)` — rejecting pit-lane drive-throughs and red-flag queues (`unverified_tyre_change`) while retaining genuine fresh and scrubbed same-compound replacements.
   - Dry-weather restriction: `old_compound` and `new_compound` in `{SOFT, MEDIUM, HARD}`, and `rainfall != True` across `[pit_in_lap - 3, ..., pit_out_lap]`.
   - Clean 3-lap consecutive baseline (`previous_lap_1/2/3` = `pit_in_lap - 3, -2, -1`): all 3 laps exist, share `old_stint_number`, have no pit events, pass `track_status == "1"`, and pass `is_valid_racing_lap` (`lap_time_seconds > 0`, `timing_is_accurate == True`, `lap_deleted == False`, `is_fastf1_generated == False`).
   - Clean pit laps: `track_status == "1"` on `pit_in_lap` and `pit_out_lap`, and no double-pit on `pit_out_lap`.
2. **Post-Cutoff Target Evaluability (`target_evaluable`):** Evaluated strictly after `prediction_timestamp` on `future_lap_1` (`pit_out_lap + 1`) and `future_lap_2` (`pit_out_lap + 2`):
   - Prediction-eligible events whose target window experiences SC/VSC, yellow/red flags, another pit stop, rain, retirement, or deleted/inaccurate laps remain inside `rebound_events_<season>.csv` with `prediction_eligible=True`, `target_evaluable=False`, `future_mean_pace=NaN`, `target_pace_delta=NaN`, and an explicit `future_*` `rejection_reason`—eliminating future-selection bias.
3. **Explicit Column Separation:** Identifiers and pre-cutoff inputs (`event_id` through `previous_mean_pace`) are separated from the trailing future/target block (`future_lap_1`, `future_lap_2`, `future_mean_pace`, `target_pace_delta`).

---

## 2. Phase 05 Baseline Counts for 2023 and 2024

These are the original Phase 05 counts before the Phase 04R weather-alignment and Phase 04R.1 yellow-rule adjustments. Current regenerated counts are recorded in Section 6.

| Metric | 2023 (Initial Training) | 2024 (Validation) | Combined (2023 + 2024) |
| :--- | ---: | ---: | ---: |
| **Candidate Pit / Stint Events Detected** | 962 | 865 | 1,827 |
| **Verified Tyre Replacements** | 833 | 775 | 1,608 |
| **Rejected Pre-Cutoff Events** (`rejected_events.csv`) | 544 | 384 | 928 |
| **Prediction-Eligible Events** (`rebound_events_<season>.csv`) | 418 | 481 | 899 |
| **Target-Evaluable Events** (`target_evaluable=True`) | 380 | 454 | 834 |
| **Eligible but Unevaluable** (`target_evaluable=False`) | 38 | 27 | 65 |
| **Target Evaluation Coverage** (`evaluable / eligible`) | 90.9% | 94.4% | 92.8% |

### Pre-Cutoff Rejection Breakdown (2023 & 2024)

| Rejection Reason | 2023 | 2024 |
| :--- | ---: | ---: |
| `safety_car_or_vsc` | 139 | 68 |
| `wet_weather_compound` | 87 | 113 |
| `unverified_tyre_change` | 78 | 49 |
| `yellow_or_red_flag` | 54 | 32 |
| `missing_pre_pit_lap` | 51 | 35 |
| `retired_in_pits_or_missing_outlap` | 31 | 25 |
| `invalid_pre_pit_timing:deleted_lap` | 30 | 20 |
| `wet_weather` | 21 | 1 |
| `pit_lane_start_lap_1` | 18 | 16 |
| `pit_stop_on_out_lap` | 16 | 17 |
| `pit_stop_in_pre_window` | 16 | 7 |
| `invalid_pre_pit_timing:inaccurate_timing` | 1 | 1 |
| `incorrect_stint_progression` | 1 | 0 |
| `ambiguous_stint_boundary` | 1 | 0 |

### Future Unevaluable Reasons Among Prediction-Eligible Events (2023 & 2024)

| Future Reason (`target_evaluable=False`) | 2023 | 2024 |
| :--- | ---: | ---: |
| `future_safety_car_or_vsc` | 16 | 2 |
| `future_yellow_or_red_flag` | 5 | 11 |
| `future_invalid_timing:deleted_lap` | 8 | 6 |
| `future_driver_retirement_or_missing_lap` | 5 | 8 |
| `future_pit_stop_in_window` | 3 | 0 |
| `future_wet_weather` | 1 | 0 |

---

## 3. Reserved 2025 & Holdout 2026 Status

- **`2025` (Reserved Backtesting):** `data/processed/rebound_events_2025.csv` was generated structurally (`114,786` bytes, `29` canonical columns matching `EVENT_COLUMNS`), alongside `2025` entries in `rejected_events.csv` and `event_provenance.csv`. Per Phase 05 isolation rules, `2025` event counts and target outcomes were **not** inspected or reported.
- **`2026` (Unseen Holdout):** Strictly untouched and blocked by `process_season()`.

---

## 4. Manual Verification Against Raw JSON Source Records

Four representative events were cross-checked directly against `data/raw/{2023,2024}/.../Race/session_laptimes.json`:

1. **`2023_bahrain_grand_prix_VER_pit_14_15` (Eligible, Evaluable):**
   - Raw Laps 11–13: `98.483`, `98.591`, `98.482` (`previous_mean_pace = 98.5187 s`).
   - Raw Lap 14 (`pin=5133.83`, `SOFT`, `life=17`) -> Lap 15 (`pout=5158.127`, `stint=2`, `SOFT`, `life=1`).
   - Raw Laps 16–17: `97.801`, `97.648` (`future_mean_pace = 97.7245 s`, `target_pace_delta = -0.7942 s`).
2. **`2024_abu_dhabi_grand_prix_ALO_pit_37_38` (Eligible Same-Compound Used Swap):**
   - Raw Laps 34–36: `89.650`, `90.225`, `90.419` (`previous_mean_pace = 90.0980 s`).
   - Raw Lap 37 (`HARD`, `life=25`) -> Lap 38 (`stint=3`, `HARD`, `life=2`, `fresh=False`).
   - Raw Laps 39–40: `88.735`, `88.937` (`future_mean_pace = 88.8360 s`, `target_pace_delta = -1.2620 s`).
3. **`2024_abu_dhabi_grand_prix_DOO_pit_22_23` (Eligible, Future Unevaluable):**
   - Raw Laps 19–21 clean (`previous_mean_pace = 90.9207 s`), clean pit 22–23 (`prediction_eligible=True`), raw Lap 24 has `del=True` -> `target_evaluable=False`, `rejection_reason='future_invalid_timing:deleted_lap'`, `target_pace_delta=NaN`.
4. **`2023_australian_grand_prix_BOT_pit_8_9` (Rejected Unverified Tyre Change):**
   - Raw Lap 8 (`pin=4640.54`, `HARD`, `life=7`, `status=451`) -> Lap 9 (`pout=5578.185`, `stint=3`, `HARD`, `life=8`, `fresh=False`) -> rejected pre-cutoff as `unverified_tyre_change`.

---

## 5. Deliverables Checklist

- [extract_events.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/src/data/extract_events.py)
- [rebound_events_2023.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/rebound_events_2023.csv) (`433` rows × `36` cols)
- [rebound_events_2024.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/rebound_events_2024.csv) (`495` rows × `36` cols)
- [rebound_events_2025.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/rebound_events_2025.csv) (`36` cols; structurally regenerated, reserved for backtesting)
- [rejected_events.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/rejected_events.csv) (`36` cols)
- [event_provenance.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/event_provenance.csv) (`20` cols; `0` duplicate `event_id`s)
- [test_extract_events.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/tests/test_extract_events.py)

---

## 6. Phase 04R.1 Results

The input feature `pit_window_yellow` is added before the future/target columns. Yellow-only code 2 on the pit-in or out-lap no longer rejects the event; yellow on a pre-pit lap and SC/VSC/red status anywhere in the five-lap window still reject it. Future-window evaluability rules are unchanged.

| Season | Post-04R eligible / evaluable | Post-04R.1 eligible / evaluable | Newly eligible | Newly rejected |
|---:|---:|---:|---:|---:|
| 2023 | 419 / 380 | 433 / 391 | 14 | 0 |
| 2024 | 482 / 455 | 495 / 467 | 13 | 0 |

All 27 changes were rejected-to-eligible transitions, and no previously eligible event became rejected. The complete event ID list and yellow-lap position breakdown are recorded in [rule_audit.md](file:///C:/Users/mitsu/Downloads/F!-Rebound/reports/rule_audit.md). 2025 was regenerated structurally only; target statistics were not inspected or reported. The full pytest suite passed (`27 passed`).
