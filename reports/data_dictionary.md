# REBOUND Phase 03 — Canonical Data Dictionary (2023–2025)

**Configuration:** [schema_mapping.json](file:///C:/Users/mitsu/Downloads/F!-Rebound/configs/schema_mapping.json)  
**Pipeline:** [normalize.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/src/data/normalize.py)  
**Scope:** Historical development seasons `2023`, `2024`, and `2025` only (`2026` holdout untouched).

---

## 1. Canonical Lap Table (`data/interim/normalized_laps_<season>.csv`, 42 Columns)

Logical primary key: `(season, race_id, driver_id, lap_number)` — verified `0` duplicates across all `77,720` rows (`2023–2025`).

| Canonical Field | Original Field | Data Type | Unit | Source | Season Availability | Transformation | Missing Representation | Timing Semantics |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `season` | *(directory)* | `int64` | year | Directory path | 2023–2025 | Cast folder name to integer | Never missing | Calendar season |
| `race_id` | *(derived)* | `str` | identifier | Race dir name | 2023–2025 | `f"{season}_{slug(race_name)}"` | Never missing | Event identifier |
| `race_name` | *(directory)* | `str` | label | Race dir name | 2023–2025 | Preserved exact GP folder name | Never missing | Event identifier |
| `circuit_id` | `session_info.Meeting.Circuit.ShortName` | `str` | identifier | `session_info.json` (2023–24) / config lookup (2025) | 2023–2025 | Lowercase ASCII slug | Never missing | Static circuit identifier |
| `driver_id` | `drv` | `str` | identifier | `laptimes` | 2023–2025 | Canonical 3-letter driver code | Never missing | Static per-driver ID |
| `driver_code` | `drv` | `str` | code | `laptimes` | 2023–2025 | Exact 3-letter FIA driver code | Never missing | Static per-driver code |
| `team` | `team` / `drivers[].team` | `str` | label | `laptimes` + `drivers.json` | 2023–2025 | `"None"` coerced; fallback to `drivers.json` | Empty / `NaN` | Team assignment for race |
| `lap_number` | `lap` | `Int64` | lap count | `laptimes` | 2023–2025 | Coerced to nullable integer (`1`-indexed) | `pd.NA` | Sequential lap index |
| `lap_time_seconds` | `time` | `float64` | seconds | `laptimes` | 2023–2025 | `"None"` -> `NaN`; numeric float | `NaN` | **Measured lap duration** (not fuel-corrected) |
| `sector_1_seconds` | `s1` | `float64` | seconds | `laptimes` | 2023–2025 | `"None"` -> `NaN`; numeric float | `NaN` (often Lap 1) | Sector 1 duration |
| `sector_2_seconds` | `s2` | `float64` | seconds | `laptimes` | 2023–2025 | `"None"` -> `NaN`; numeric float | `NaN` | Sector 2 duration |
| `sector_3_seconds` | `s3` | `float64` | seconds | `laptimes` | 2023–2025 | `"None"` -> `NaN`; numeric float | `NaN` | Sector 3 duration |
| `stint_number` | `stint` | `Int64` | stint count | `laptimes` | 2023–2025 | `"None"` -> `pd.NA`; nullable `Int64` (`1`-indexed) | `pd.NA` (`446` in 2025) | Increments on out-lap |
| `tyre_compound` | `compound` | `str` | category | `laptimes` | 2023–2025 | `"None"` -> `pd.NA`; string | `pd.NA` (`35` in 2023, `503` in 2025) | Compound fitted on lap |
| `tyre_age_laps` | `life` | `Int64` | laps | `laptimes` | 2023–2025 | `"None"` -> `pd.NA`; nullable `Int64` (`1`-indexed on fresh stint) | `pd.NA` (`35` in 2023, `526` in 2025) | Cumulative laps on tyre set |
| `fresh_tyre` | `fresh` | `boolean` | flag | `laptimes` | 2023–2025 | Boolean (`True`/`False`) | `pd.NA` | New vs used tyre at stint start |
| `pit_in_time` | `pin` | `float64` | seconds | `laptimes` | 2023–2025 | `"None"` -> `NaN`; numeric float | `NaN` on non-in-laps | **Session-relative** pit entry time from `t0_date` |
| `pit_out_time` | `pout` | `float64` | seconds | `laptimes` | 2023–2025 | `"None"` -> `NaN`; numeric float | `NaN` on non-out-laps | **Session-relative** pit exit time from `t0_date` |
| `lap_start_time` | `lST` | `float64` | seconds | `laptimes` | 2023–2025 | Numeric float | `NaN` | **Session-relative** lap start from `t0_date` |
| `lap_end_time` | `sesT` | `float64` | seconds | `laptimes` | 2023–2025 | Numeric float | `NaN` | **Session-relative** lap end from `t0_date` |
| `track_status` | `status` | `str` | code string | `laptimes` | 2023–2025 | `"None"` -> `pd.NA`; preserved as digit string | `pd.NA` | Concatenated status codes during lap (`"1"`=clear) |
| `timing_is_accurate` | `iacc` | `boolean` | flag | `laptimes` | 2023–2025 | Boolean (`True`/`False`) | `pd.NA` | FastF1 timing sync check |
| `track_temperature` | `wTT` | `float64` | °C | `laptimes` (pre-joined) | 2023–2025 | Numeric float | `NaN` | Pre-joined weather sample (see `weather_sample_time`) |
| `air_temperature` | `wAT` | `float64` | °C | `laptimes` (pre-joined) | 2023–2025 | Numeric float | `NaN` | Pre-joined ambient air temp |
| `humidity` | `wH` | `float64` | % | `laptimes` (pre-joined) | 2023–2025 | Numeric float | `NaN` | Pre-joined relative humidity |
| `rainfall` | `wR` | `boolean` | flag | `laptimes` (pre-joined) | 2023–2025 | Boolean (`True`/`False`) | `pd.NA` | Pre-joined rainfall indicator |
| `wind_speed` | `wWS` | `float64` | m/s | `laptimes` (pre-joined) | 2023–2025 | Numeric float | `NaN` | Pre-joined wind speed |
| `wind_direction` | `wWD` | `Int64` | degrees (0–359) | `laptimes` (pre-joined) | 2023–2025 | Nullable `Int64` | `pd.NA` | Pre-joined compass bearing |
| `pressure` | `wP` | `float64` | mbar | `laptimes` (pre-joined) | 2023–2025 | Numeric float | `NaN` | Pre-joined atmospheric pressure |
| `driver_number` | `dNum` | `str` | car number | `laptimes` | 2023–2025 | `"None"` -> `pd.NA`; string | `pd.NA` | Car racing number |
| `lap_start_utc` | `lSD` | `str` | UTC ISO 8601 | `laptimes` | 2023–2025 | Normalized to `YYYY-MM-DDTHH:MM:SS.ffffffZ` | `pd.NA` | **Absolute UTC** lap start timestamp |
| `weather_sample_time` | `wT` | `float64` | seconds | `laptimes` (pre-joined) | 2023–2025 | Numeric float | `NaN` | **Session-relative** timestamp of pre-joined weather sample |
| `sector_1_session_time` | `s1T` | `float64` | seconds | `laptimes` | 2023–2025 | `"None"` -> `NaN` | `NaN` | **Session-relative** Sector 1 completion |
| `sector_2_session_time` | `s2T` | `float64` | seconds | `laptimes` | 2023–2025 | `"None"` -> `NaN` | `NaN` | **Session-relative** Sector 2 completion |
| `sector_3_session_time` | `s3T` | `float64` | seconds | `laptimes` | 2023–2025 | `"None"` -> `NaN` | `NaN` | **Session-relative** Sector 3 completion |
| `position` | `pos` | `Int64` | rank (1–20) | `laptimes` | 2023–2025 | `"None"` -> `pd.NA` | `pd.NA` | Running race position at lap end |
| `is_personal_best` | `pb` | `boolean` | flag | `laptimes` | 2023–2025 | `"None"` -> `pd.NA`; boolean | `pd.NA` | Official personal-best lap flag |
| `lap_deleted` | `del` | `boolean` | flag | `laptimes` | 2023–2025 | Boolean | `pd.NA` | Stewards lap deletion flag |
| `lap_deleted_reason` | `delR` | `str` | text | `laptimes` | 2023–2025 | `"None"` -> `pd.NA` | `pd.NA` | Stewards deletion note |
| `is_fastf1_generated` | `ff1G` | `boolean` | flag | `laptimes` | 2023–2025 | Boolean | `pd.NA` | Synthetic/partial lap flag |
| `source_format` | *(adapter)* | `str` | metadata | Adapter | 2023–2025 | `combined_session_laptimes` (2023–24) or `per_driver_laptimes` (2025) | Never missing | Ingestion provenance |
| `source_file` | *(adapter)* | `str` | path | Adapter | 2023–2025 | Relative raw JSON file path | Never missing | Traceability to raw byte file |

### Preserved-Unmapped Source Lap Fields
The 7 remaining source fields in `laptimes` (`ms1`, `ms2`, `ms3` OpenF1 mini-sector strings; `vi1`, `vi2`, `vfl`, `vst` speed traps) were intentionally excluded from the canonical CSVs as non-requested auxiliary fields, while remaining intact inside `data/raw/`.

---

## 2. Normalized Weather Table (`data/interim/normalized_weather_<season>.csv`, 14 Columns)

Retained separately because `weather_sample_time` in pre-joined `laptimes` exceeded `lap_end_time` on `18` laps in 2024 and `23` laps in 2025.

| Canonical Field | Original Field | Data Type | Unit | Source | Season Availability | Transformation & Timing Semantics |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `season`, `race_id`, `race_name`, `circuit_id` | *(metadata)* | `int64` / `str` | identifier | Context | 2023–2025 | Same canonical keys as lap table |
| `weather_time_seconds` | `wT` | `float64` | seconds | `weather.json` | 2023–2025 | **Session-relative** seconds from `t0_date` |
| `weather_utc` | `wT` + `t0_date` | `str` | UTC ISO 8601 | `weather.json` + `session_info.json` | 2023–2024 (`NaN` in 2025) | Derived UTC timestamp when `t0_date` exists (`session_info.json` absent in 2025) |
| `air_temperature` | `wAT` | `float64` | °C | `weather.json` | 2023–2025 | Ambient temperature |
| `track_temperature` | `wTT` | `float64` | °C | `weather.json` | 2023–2025 | Asphalt surface temperature |
| `humidity` | `wH` | `float64` | % | `weather.json` | 2023–2025 | Relative humidity |
| `pressure` | `wP` | `float64` | mbar | `weather.json` | 2023–2025 | Atmospheric pressure |
| `rainfall` | `wR` | `boolean` | flag | `weather.json` | 2023–2025 | Rain indicator |
| `wind_direction` | `wWD` | `Int64` | degrees | `weather.json` | 2023–2025 | Wind bearing (0–359) |
| `wind_speed` | `wWS` | `float64` | m/s | `weather.json` | 2023–2025 | Wind speed |
| `source_file` | *(adapter)* | `str` | path | Adapter | 2023–2025 | Relative raw `weather.json` path |

---

## 3. Normalized Race-Control (`normalized_rcm_<season>.csv`) & Track-Status (`normalized_track_status_<season>.csv`) Tables

- **`normalized_rcm_<season>.csv` (14 cols, 2023–2025):** `season`, `race_id`, `race_name`, `circuit_id`, `rcm_time_utc` (from `rcm.time`, whole-second UTC ISO 8601), `category` (`cat`), `message` (`msg`), `status`, `flag`, `scope`, `sector` (`float64`), `driver_number` (`dNum`), `lap_number` (`lap`, `Int64` with `"None"`/`float` coerced), `source_file`.
- **`normalized_track_status_<season>.csv` (9 cols, 2023–2024 only):** `season`, `race_id`, `race_name`, `circuit_id`, `status_time_seconds` (`Time`, session-relative seconds), `status_time_utc` (`Time + t0_date`), `status_code` (`Status`), `status_message` (`Message`), `source_file`. Absent in `2025` because `session_info.json` is unavailable upstream.
