# REBOUND Phase 01 — Dataset Sufficiency & Availability Assessment

**Assessment Basis:** Verified repository inventory ([repository_inventory.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/manifests/repository_inventory.csv)), `TracingInsights/2026/DATA_REFERENCE.md`, and sampled 2023–2025 JSON schemas ([schema_comparison.md](file:///C:/Users/mitsu/Downloads/F!-Rebound/reports/schema_comparison.md)). No sample counts or target values were computed or fabricated; 2026 data payloads were not inspected.

---

## 1. Requirement-by-Requirement Sufficiency Matrix

| Requirement | Status | Confirmed Source & Fields (2023–2025 Verified) | Docs-Only / Caveats |
| :--- | :--- | :--- | :--- |
| **Previous complete lap times** (last 3 complete racing laps before pit-in) | **Confirmed** | `<DRV>/laptimes.json`: `lap`, `time` (seconds), `iacc`, `ff1G`, `del`, `pin`, `pout` | Filter out `time == "None"`, `ff1G == True`, `del == True`, and require `iacc == True` and `pin == "None"` / `pout == "None"` for clean pre-pit racing laps. |
| **Tyre compounds before & after replacement** | **Confirmed** | `<DRV>/laptimes.json`: `compound` (`SOFT`/`MEDIUM`/`HARD`/`INTERMEDIATE`/`WET`/`UNKNOWN`) on pit-in lap (old stint) and out-lap (new stint) | `"UNKNOWN"` is documented as a possible fallback value; filter/validate during cleaning. |
| **Old and new tyre age** | **Confirmed** | `<DRV>/laptimes.json`: `life`, `fresh`, `stint` | **Doc discrepancy:** `DATA_REFERENCE.md` states `TyreLife=0` at stint start, but observed data uses **`life=1`** on Lap 1 and fresh out-laps (`prior_laps + 1` on used out-laps). |
| **Pit-entry and pit-exit identification** | **Confirmed** | `<DRV>/laptimes.json`: `pin` (pit-in session time on in-lap), `pout` (pit-out session time on out-lap), `stint` increment | Both `pin` and `pout` use `"None"` string when absent. Multi-lap pit stops (e.g., red flag in pits) or pit-lane drive-throughs without tyre change (`stint` / `compound` / `life` check) must be explicitly handled in cleaning logic. |
| **First 2 complete racing laps after out-lap** (prediction target) | **Confirmed** | `<DRV>/laptimes.json`: `lap == outlap + 1` and `lap == outlap + 2`, `time` (seconds), `iacc`, `ff1G`, `del`, `pin`, `pout` | Target window may be invalid if driver pits again immediately, retires (`time == "None"`, `ff1G == True`), or encounters SC/VSC/Yellow/Red flag; requires strict target-validity filtering. |
| **Track temperature** | **Confirmed** | `weather.json`: `wTT` (°C) indexed by `wT`; also pre-joined `wTT` in `<DRV>/laptimes.json` | 100% file coverage across all 70 races in 2023–2025 (and 23/23 in 2026). |
| **Weather information** | **Confirmed** | `weather.json` & `<DRV>/laptimes.json`: `wAT`, `wTT`, `wH`, `wP`, `wR`, `wWD`, `wWS`, `wT` | Approx. 1-minute sampling. Must verify `wT <= outlap_sesT` when joining to out-lap to prevent future weather leakage. |
| **Green-flag condition verification** | **Confirmed (with 2025 caveat)** | `<DRV>/laptimes.json`: `status` string (`"1"` = all clear; `"12"`, `"4"`, `"5"`, `"6"`, `"7"` indicate yellow/SC/red/VSC); `rcm.json` (`flag`, `cat`, `msg`, `lap`, `time`) | `session_info.json` (`track_status` stream) is available in 2023 & 2024, **but missing in all 24 races of 2025**. Therefore, green-flag filtering across 2023–2025 must rely primarily on `<DRV>/laptimes.json["status"] == "1"` (and optionally `rcm.json`), not `session_info.json`. |
| **Chronological prediction timestamps** | **Confirmed** | `<DRV>/laptimes.json`: `sesT` (end of out-lap in session seconds), `lST` (lap start in session seconds), `lSD` (UTC ISO timestamp) | `sesT` on the out-lap gives the exact chronological prediction timestamp in session seconds; `lSD + time` (or `lSD` of next lap) anchors calendar UTC ordering across races/seasons. |

---

## 2. Confirmed vs. Documentation-Only / Unusable Fields

- **Confirmed across all seasons (2023–2025 verified; 2026 file availability confirmed):**
  - Per-driver `<DRV>/laptimes.json` (42 fields), `weather.json` (8 fields), `rcm.json` (9 fields), `drivers.json`, `corners.json`.
- **Available only in specific seasons (do NOT make mandatory across the core pipeline):**
  - `session_laptimes.json`: 22/22 (2023), 24/24 (2024), **0/24 (2025)**, 23/23 (2026). *Workaround:* Build race lap tables by concatenating per-driver `<DRV>/laptimes.json`.
  - `session_info.json`: 22/22 (2023), 24/24 (2024), **0/24 (2025)**, 23/23 (2026). *Workaround:* Use `<DRV>/laptimes.json["status"]` and `rcm.json` for track-status verification.
  - `overtakes.json`: 0/70 (2023–2025), 23/23 (2026). *Not usable* as a model input since it does not exist in 2023–2025.
  - `cor.json`: 1/23 in 2026 only (`Australian Grand Prix`); ignore.
- **Documentation discrepancy to account for in Phase 02+:**
  - `DATA_REFERENCE.md` describes `fresh=true` as *"TyreLife=0 at stint start"*, whereas observed historical records start at `life=1` on fresh stints.

---

## 3. Recommendation

**Proceed with TracingInsights as the primary data source for REBOUND.**

### Justification
1. **Complete historical coverage:** All 70 Grand Prix races across `2023` (22), `2024` (24), and `2025` (24) have `Race` folders with `100%` availability of per-driver `laptimes.json`, `weather.json`, and `rcm.json`.
2. **All core predictors and target signals are confirmed:** Pre-pit lap times, pit-in/out timestamps (`pin`, `pout`), compound/stint/tyre-age (`compound`, `stint`, `life`, `fresh`), track/air weather (`wTT`, `wAT`, `wH`, `wP`, `wR`, `wWS`, `wWD`), green-flag status (`status`), and chronological out-lap end timestamps (`sesT`, `lSD`) are present in every driver `laptimes.json` across 2023–2025.
3. **Holdout 2026 readiness:** All 23 races currently in `TracingInsights/2026` have `100%` file availability for `<DRV>/laptimes.json`, `weather.json`, and `rcm.json`, ensuring pipeline compatibility when final evaluation occurs.

### Key Engineering Guardrails for Next Phase (Selective Download & Ingestion)
- Download **only** `<GP>/Race/<DRV>/laptimes.json`, `<GP>/Race/weather.json`, `<GP>/Race/rcm.json`, `<GP>/Race/drivers.json` (and optionally `corners.json`), **skipping** `*_tel.json`, `radio/`, `images/`, and non-Race sessions—reducing download volume from ~55+ GB across repos to a small fraction (~tens of MB).
- Build race tables from `<DRV>/laptimes.json` rather than `session_laptimes.json` so `2023`, `2024`, `2025`, and `2026` follow one identical ingestion path.
- Treat `"None"` strings explicitly as missing values and enforce `wT <= outlap_sesT` when attaching weather features.
