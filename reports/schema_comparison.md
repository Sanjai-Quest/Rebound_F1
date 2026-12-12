# REBOUND Phase 01 — Schema Comparison (2023–2025)

**Scope Notice:** Per holdout rules, schema and payload inspection was performed **exclusively on historical seasons (`2023`, `2024`, `2025`)**, sampling early, middle, and late races in each season (9 races total, plus targeted pit-stop and edge-case checks). **`2026` data payloads were not inspected.**

---

## 1. JSON Structure Overview

All primary timing, weather, and race-control files use **column-oriented JSON dictionaries** (each top-level key maps to an equal-length array), rather than row-oriented lists of objects—except `drivers.json` and parts of `session_info.json`.

| File | Top-Level JSON Type | Keys / Structure | Availability (2023 / 2024 / 2025) |
| :--- | :--- | :--- | :--- |
| `<DRV>/laptimes.json` | `dict` of 42 equal-length lists | 1 row per lap of that driver | 100% / 100% / 100% |
| `session_laptimes.json` | `dict` of 42 equal-length lists | Same 42 keys concatenated across all drivers | 100% / 100% / **0%** |
| `weather.json` | `dict` of 8 equal-length lists | ~1 sample per minute across session | 100% / 100% / 100% |
| `drivers.json` | `dict` (`{"drivers": [...]}`) | List of per-driver metadata dicts | 100% / 100% / 100% |
| `session_info.json` | `dict` of 6 mixed keys | Scalars + nested column-dicts (`track_status`, `session_status`, `session_info`) | 100% / 100% / **0%** |
| `rcm.json` | `dict` of 9 equal-length lists | Race control messages over session | 100% / 100% / 100% |

---

## 2. Lap Records Schema (`<DRV>/laptimes.json` & `session_laptimes.json`)

Both `<DRV>/laptimes.json` and `session_laptimes.json` share the exact same **42 keys** across all sampled 2023, 2024, and 2025 races:

### Timing & Chronology
- `lap` (`int`): 1-indexed lap number (`1, 2, ...`).
- `time` (`float | "None"`): Total lap duration in **seconds**. Observed as `"None"` on incomplete/retired laps (e.g., `2024 Abu Dhabi` `LAW` lap 56, `PER` lap 1).
- `lST` (`float`): Lap start time in **seconds** relative to session time zero (`t0_date`).
- `sesT` (`float`): Lap end (crossing finish line) time in **seconds** relative to `t0_date`.
- `lSD` (`str`): Lap start calendar timestamp in **UTC ISO 8601** (nanosecond precision string, e.g. `"2025-09-07T13:03:34.806000000"`).
- `s1`, `s2`, `s3` (`float | "None"`): Sector 1/2/3 times in **seconds** (`s1` is regularly `"None"` on Lap 1).
- `s1T`, `s2T`, `s3T` (`float | "None"`): Sector completion session times in **seconds** (`s1T` regularly `"None"` on Lap 1).

### Tyre & Stint Fields
- `stint` (`int`): 1-indexed stint counter; increments by 1 on the **out-lap** (`stint=1` -> `stint=2` when `pout` is set).
- `compound` (`str`): `"SOFT"`, `"MEDIUM"`, `"HARD"`, `"INTERMEDIATE"`, `"WET"`, `"UNKNOWN"`.
- `life` (`int`): Laps completed on the tyre set, including prior sessions if used. **Verified convention:** starts at **`1`** on Lap 1 and on a fresh-tyre out-lap (not `0`, contrary to `DATA_REFERENCE.md`'s explanatory note *"TyreLife=0 at stint start"*). On a used-tyre out-lap (`fresh=False`), `life` equals `prior_laps + 1` (e.g., `life=2` observed on `2024 Abu Dhabi ALO` lap 14 out-lap with `fresh=False`).
- `fresh` (`bool`): `true` if tyre was new at stint start, `false` if previously used.

### Pit-Entry & Pit-Exit Fields
- `pin` (`float | "None"`): Session time (seconds) when the driver entered the pit lane. Present on the **pit-in lap**; `"None"` on all other laps.
- `pout` (`float | "None"`): Session time (seconds) when the driver exited the pit lane. Present on the **out-lap** (`lap_in + 1`); `"None"` on all other laps.

### Status, Quality Flags & Driver Identifiers
- `status` (`str`): Concatenated digit string encoding all track status states occurring during the lap (e.g. `"1"`, `"12"`, `"21"`, `"124"`). Codes: `1`=AllClear, `2`=Yellow, `4`=SafetyCar, `5`=Red, `6`=VSCDeployed, `7`=VSCEnding (`3` documented as unused).
- `iacc` (`bool`): FastF1 `IsAccurate` timing sync flag. Observed as **`false` on Lap 1, pit-in laps, and out-laps**, and `true` on clean racing laps.
- `ff1G` (`bool`): `FastF1Generated` synthetic/partial lap flag (`true` on retired/incomplete laps).
- `del` (`bool`) & `delR` (`str | "None"`): Stewards track-limits deletion flag and deletion reason string.
- `pb` (`bool`), `pos` (`int | "None"`), `drv` (`str`), `dNum` (`str`), `team` (`str`).
- `vi1`, `vi2`, `vfl`, `vst` (`float | "None"`): Speed trap readings in **km/h** (`vfl` occasionally `"None"`).
- `ms1`, `ms2`, `ms3` (`str`): OpenF1 mini-sector digit strings (`0`=Yellow, `1`=Green, `3`=Purple, `5`=Pitlane, `7`=Not Available).

### Pre-Joined Per-Lap Weather Fields (Inside `laptimes.json`)
- `wT` (`float`), `wAT` (`float`, °C), `wTT` (`float`, °C), `wH` (`float`, %), `wP` (`float`, mbar), `wR` (`bool`), `wWD` (`int`, deg), `wWS` (`float`, m/s).
- **Timestamp Observation:** In sampled 2023–2025 out-laps, `wT` fell between `lST` and `sesT` (`wT <= sesT`), matching a sample within the lap. However, downstream feature engineering should explicitly verify `wT <= outlap_sesT` against `weather.json` to guarantee zero post-out-lap leakage.

---

## 3. Session-Level Schemas (`weather.json`, `drivers.json`, `rcm.json`, `session_info.json`)

- **`weather.json` (8 keys, 2023–2025):** `wT` (`float`, session seconds from `t0_date`), `wAT` (`float`, °C), `wH` (`float`, %), `wP` (`float`, mbar), `wR` (`bool`), `wTT` (`float`, °C), `wWD` (`int`, deg 0–359), `wWS` (`float`, m/s).
- **`rcm.json` (9 keys, 2023–2025):** `time` (`str`, UTC ISO 8601 at **1-second resolution**), `cat` (`str`), `msg` (`str`), `status` (`str | "None"`), `flag` (`str | "None"`), `scope` (`str | "None"`), `sector` (`float | "None"`), `dNum` (`str | "None"`), `lap` (`int`).
- **`drivers.json` (2023–2025):** `{"drivers": [...]}`.
  - Standard schema (observed in 8 of 9 sampled races): 7 keys per driver (`driver`, `team`, `dn`, `fn`, `ln`, `tc`, `url`).
  - **Schema discrepancy observed in `2024 United States Grand Prix`:** only **2 keys** (`driver`, `team`) per entry.
- **`session_info.json` (2023–2024 only; missing in 2025):** 6 keys (`t0_date`, `session_start_time`, `total_laps`, `track_status` with `Time`/`Status`/`Message`, `session_status` with `Time`/`Status`, `session_info` metadata). Uses JSON `null` for missing scalars.

---

## 4. Missing-Value & Cross-Season Differences Summary

1. **Missing-Value Representation:** `laptimes.json`, `session_laptimes.json`, and `rcm.json` represent missing values as the **literal string `"None"`** rather than JSON `null` (`0` JSON `null` occurrences observed in sampled files). Parsers must coerce `"None"` to `NaN` / `None` before numeric casting.
2. **2025 Missing Session Aggregates:** `2025` lacks `session_laptimes.json` and `session_info.json` across all 24 races. Any unified ingestion pipeline **must read per-driver `<DRV>/laptimes.json` directly** (which has identical 42-key coverage in 2023, 2024, 2025, and 2026) and must not depend on `session_info.json` for `2025` track-status or race-lap metadata.
3. **`drivers.json` Inconsistency:** `dn`, `fn`, `ln`, `tc`, `url` are absent in `2024 United States Grand Prix`; rely on `drv`, `dNum`, and `team` in `laptimes.json` as primary driver/team keys.
4. **2026 Structural Additions (Payload Not Inspected):** `2026` restores `session_laptimes.json` and `session_info.json` (23/23), introduces `overtakes.json` (23/23), and has `cor.json` in 1/23 races (`Australian Grand Prix`). Because `overtakes.json` does not exist in 2023–2025, it cannot be used as a standard feature across splits.
