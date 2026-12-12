# REBOUND Phase 03 — Schema Normalization Report

**Execution Date:** 2026-12-12  
**Pipeline:** [normalize.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/src/data/normalize.py)  
**Config:** [schema_mapping.json](file:///C:/Users/mitsu/Downloads/F!-Rebound/configs/schema_mapping.json)  
**Machine-Readable Summary:** [normalization_summary.json](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/manifests/normalization_summary.json)  
**Tests:** [test_normalize.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/tests/test_normalize.py) (`10/10` total project tests passing via `pytest`)  
**Holdout Compliance:** `2026` (`data/holdout/2026/`) was strictly blocked and untouched.

---

## 1. Input vs. Output Row Counts (2023–2025)

All `70` historical races (`2023–2025`) were normalized with **zero dropped rows**, **zero duplicate logical keys** `(season, race_id, driver_id, lap_number)`, **zero driver-metadata join mismatches**, **zero conversion errors**, and **zero unrecognized lap fields**.

| Season | Races | Lap Source Format | Input Lap Rows | Output Lap Rows | Duplicate Keys | Weather Rows | RCM Rows | Track Status Rows |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **2023** | 22 | `combined_session_laptimes` | 24,422 | 24,422 | 0 | 3,619 | 1,849 | 263 |
| **2024** | 24 | `combined_session_laptimes` | 26,606 | 26,606 | 0 | 3,690 | 2,131 | 220 |
| **2025** | 24 | `per_driver_laptimes` (`479` files) | 26,692 | 26,692 | 0 | 3,781 | 2,178 | 0 *(no `session_info.json`)* |
| **Total** | **70** | — | **77,720** | **77,720** | **0** | **11,090** | **6,158** | **483** |

### Generated `data/interim/` Files (`29.92 MiB` total)

- `data/interim/normalized_laps_2023.csv` (`24,422` rows × `42` cols, `8.49 MiB`)
- `data/interim/normalized_laps_2024.csv` (`26,606` rows × `42` cols, `9.24 MiB`)
- `data/interim/normalized_laps_2025.csv` (`26,692` rows × `42` cols, `9.04 MiB`)
- `data/interim/normalized_weather_2023.csv` (`3,619` rows × `14` cols, `0.64 MiB`)
- `data/interim/normalized_weather_2024.csv` (`3,690` rows × `14` cols, `0.66 MiB`)
- `data/interim/normalized_weather_2025.csv` (`3,781` rows × `14` cols, `0.57 MiB`)
- `data/interim/normalized_rcm_2023.csv` (`1,849` rows × `14` cols, `0.36 MiB`)
- `data/interim/normalized_rcm_2024.csv` (`2,131` rows × `14` cols, `0.42 MiB`)
- `data/interim/normalized_rcm_2025.csv` (`2,178` rows × `14` cols, `0.42 MiB`)
- `data/interim/normalized_track_status_2023.csv` (`263` rows × `9` cols, `0.04 MiB`)
- `data/interim/normalized_track_status_2024.csv` (`220` rows × `9` cols, `0.03 MiB`)

---

## 2. Schema Differences & Observed Data Anomalies

1. **Combined vs. Per-Driver Lap Files:** `2023` (`22` races) and `2024` (`24` races) were parsed via `session_laptimes.json`; `2025` (`24` races) lacked `session_laptimes.json` and was aggregated from `479` individual `<DRV>/laptimes.json` files via `load_race_laps_adapter()`.
2. **Missing-Value Encoding (`"None"` Strings):** Numeric, categorical, and boolean fields (`time`, `s1`, `s2`, `s3`, `pin`, `pout`, `stint`, `life`, `compound`, `pb`, `rcm.lap`) contained literal `"None"` strings rather than JSON `null`. All were normalized to `NaN` / `pd.NA` without dropping rows.
3. **2025 Missing Tyre & Stint Metadata on Selected Laps:** In `2025`, `stint_number` (`446` nulls), `tyre_compound` (`503` nulls), and `tyre_age_laps` (`526` nulls) are missing on a subset of laps (compared to `0`/`35`/`35` in `2023` and `0`/`0`/`0` in `2024`). Preserved as `pd.NA` for Phase 04 validation/cleaning.
4. **Inconsistent `drivers.json` Metadata:** `80` driver entries in `2023` and `159` entries in `2024` contain only `{"driver", "team"}` (omitting `dn`, `fn`, `ln`, `tc`, `url`), and `ANT` appears as both `"Kimi Antonelli"` and `"Andrea Kimi Antonelli"`. Using `driver_code` (`drv`) as `driver_id` achieved `0` join mismatches across all `77,720` laps.
5. **`2025` Missing `session_info.json`:** `circuit_id` for `2025` races was resolved cleanly using the verified `2023–2024` circuit metadata mapping in `configs/schema_mapping.json`. Because `t0_date` is absent in `2025`, `weather_utc` in `normalized_weather_2025.csv` is `NaN` (preserving `weather_time_seconds` directly) and `normalized_track_status_2025.csv` is not generated (`rcm` and per-lap `track_status` remain preserved).
6. **Pre-Joined Weather Timing Caveat (Anti-Leakage Finding):** Comparing `weather_sample_time` (`wT`) against `lap_end_time` (`sesT`) inside `normalized_laps_*.csv` revealed **`18` laps in `2024`** and **`23` laps in `2025`** (`0` in `2023`) where FastF1's pre-joined weather sample timestamp is strictly *after* `lap_end_time`. Retaining `normalized_weather_<season>.csv` separately enables strict `weather_time_seconds <= outlap_end_time` joins in feature engineering.

---

## 3. Unresolved / Excluded Fields

- **Unrecognized lap fields:** `[]` (none — all `42` source keys in every `2023–2025` lap file were accounted for).
- **Intentionally unmapped auxiliary lap fields (`7` keys):** `ms1`, `ms2`, `ms3` (OpenF1 mini-sector encodings) and `vi1`, `vi2`, `vfl`, `vst` (speed trap km/h readings) were omitted from the canonical CSV tables while remaining preserved in `data/raw/`.
- **Conversion errors:** `0` across all `77,720` lap rows, `11,090` weather rows, `6,158` RCM rows, and `483` track-status rows.
