# REBOUND Phase 01 — Repository Audit Report

**Audit Date:** 2026-12-12  
**Audit Script:** [inspect_repositories.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/src/data/inspect_repositories.py)  
**Machine-Readable Inventory:** [repository_inventory.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/manifests/repository_inventory.csv) (`2,643` rows)  
**Reference Documentation:** `TracingInsights/2026/DATA_REFERENCE.md` (fetched via raw URL; HTTP 200)

---

## 1. Repository Accessibility, Metadata & Tree Inspection Behavior

All four repositories are publicly accessible via GitHub REST API and GitHub directory listings. None were cloned.

| Season | Repository | Role | Default Branch | Audited Commit SHA | Size (KB) | Archived | Last Pushed (UTC) | License (SPDX) | Recursive Tree API Behavior |
| :--- | :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- | :--- |
| **2023** | `TracingInsights/2023` | Initial training | `main` | `737c84d3ae14b9883a671ca248d015b69cf1cb58` | `18,989,183` (~18.1 GiB) | `False` | `2026-10-30T21:47:27Z` | `MIT` | HTTP `200`, `truncated=True` |
| **2024** | `TracingInsights/2024` | Validation | `main` | `d1543a71370d9b617b627319f8ad80b2f85dfd5e` | `19,468,027` (~18.6 GiB) | `False` | `2026-10-30T21:50:50Z` | `MIT` | HTTP `200`, `truncated=True` |
| **2025** | `TracingInsights-Archive/2025` | Backtesting | `main` | `f7a5324cae589ecdbfbf15a114b784dec180b1f6` | `15,398,453` (~14.7 GiB) | `False` | `2026-04-14T07:50:08Z` | `Apache-2.0` | HTTP `500` (server timeout/size) |
| **2026** | `TracingInsights/2026` | Unseen holdout | `main` | `c630979ebb5a7ecf58baf0dcb36641a2a89fe509` | `5,601,556` (~5.3 GiB) | `False` | `2026-12-07T05:03:52Z` | `Apache-2.0` | HTTP `500` (server timeout/size) |

> **Tree Inspection Handling:** Because `?recursive=1` returned truncated trees for 2023/2024 and HTTP `500` for 2025/2026 (due to tens of thousands of per-lap `*_tel.json` telemetry files), `inspect_repositories.py` fell back to directory-level inspection (top-level → Grand Prix → `Race` → per-driver folder) pinned to each repository's audited commit SHA.

---

## 2. Grand Prix Coverage & Calendar Differences

| Season | GP Directories | `Race` Directories | Driver `laptimes.json` Files | Races With < Standard Driver Count |
| :--- | ---: | ---: | ---: | :--- |
| **2023** | 22 | 22 | 438 | `Qatar Grand Prix` (19), `Singapore Grand Prix` (19) |
| **2024** | 24 | 24 | 478 | `Australian Grand Prix` (19), `São Paulo Grand Prix` (19) |
| **2025** | 24 | 24 | 479 | `Spanish Grand Prix` (19) |
| **2026** | 23 | 23 | 504 | `Australian Grand Prix` (21), `São Paulo Grand Prix` (21) *(22-car grid baseline)* |

### Calendar Differences Across Repositories

Out of 25 distinct Grand Prix folder names observed across 2023–2026, **21** appear in all four seasons. The 4 differences are:

- `Chinese Grand Prix`: Absent in `2023`; present in `2024`, `2025`, `2026`.
- `Emilia Romagna Grand Prix`: Absent in `2023` (cancelled) and `2026`; present in `2024`, `2025`.
- `Saudi Arabian Grand Prix`: Present in `2023`, `2024`, `2025`; **absent in `2026`**.
- `Barcelona Grand Prix`: Present **only in `2026`** (alongside `Spanish Grand Prix`).

Every Grand Prix directory discovered across all four repositories contains a `Race/` subdirectory (`100%` of listed GP directories have `Race/`). No Grand Prix had an empty or missing `Race/` directory, and every discovered driver folder inside `Race/` contained `laptimes.json` (`0` missing driver `laptimes.json` files).

---

## 3. Session Directory Structures & Exclusions

Each Grand Prix directory follows one of two weekend layouts:

- **Standard Weekend:** `Practice 1`, `Practice 2`, `Practice 3`, `Qualifying`, `Race`
  - 2023: 16 races · 2024: 18 races · 2025: 18 races · 2026: 17 races
- **Sprint Weekend:**
  - 2023 (6 races): `Practice 1`, `Qualifying`, `Race`, `Sprint`, `Sprint Shootout`
  - 2024 (6 races), 2025 (6 races), 2026 (6 races): `Practice 1`, `Qualifying`, `Race`, `Sprint`, `Sprint Qualifying`

### Explicitly Excluded Artifacts

In accordance with Phase 01 scope:
- Excluded sessions: `Practice 1`, `Practice 2`, `Practice 3`, `Qualifying`, `Sprint`, `Sprint Qualifying`, `Sprint Shootout`.
- Excluded top-level testing/infra folders: `Pre-Season Testing` (2023–2026), `Pre-Season Testing 1` & `Pre-Season Testing 2` (2026), `.github`, `cache`, `cache_preseason`, `cache_joblib/joblib`, `fastf1_cache`, `images`, `schemas`, `sections`.
- Excluded per-driver/session files: high-frequency telemetry (`{lap}_tel.json`), team radio audio/indexes (`radio/*.mp3`, `team_radio.json`), and images.

---

## 4. Relevant Race File Discovery

Every `Race/` directory contains 3-letter uppercase driver subdirectories (`VER`, `HAM`, `LEC`, etc.) plus session-level JSON files:

| File (under `<GP>/Race/`) | 2023 (22 races) | 2024 (24 races) | 2025 (24 races) | 2026 (23 races) | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `<DRV>/laptimes.json` | 438 / 438 | 478 / 478 | 479 / 479 | 504 / 504 | 100% of driver folders in all seasons |
| `weather.json` | 22 / 22 | 24 / 24 | 24 / 24 | 23 / 23 | 100% coverage |
| `drivers.json` | 22 / 22 | 24 / 24 | 24 / 24 | 23 / 23 | 100% coverage |
| `rcm.json` | 22 / 22 | 24 / 24 | 24 / 24 | 23 / 23 | 100% coverage |
| `corners.json` | 22 / 22 | 24 / 24 | 24 / 24 | 23 / 23 | 100% coverage (circuit metadata) |
| `session_laptimes.json` | 22 / 22 | 24 / 24 | **0 / 24** | 23 / 23 | **Missing in all 2025 races** |
| `session_info.json` | 22 / 22 | 24 / 24 | **0 / 24** | 23 / 23 | **Missing in all 2025 races** |
| `overtakes.json` | 0 / 22 | 0 / 24 | 0 / 24 | 23 / 23 | Added in 2026 only |
| `cor.json` | 0 / 22 | 0 / 24 | 0 / 24 | 1 / 23 | Inconsistent extra file (`Australian Grand Prix` 2026 only) |
| `team_radio.json` *(excluded)* | 22 / 22 | 24 / 24 | 0 / 24 | 19 / 23 | Excluded from modeling; absent in 2025 and 4 races of 2026 |

---

## 5. Licensing & Attribution Requirements

- **2023 & 2024 (`TracingInsights/2023`, `TracingInsights/2024`):** Licensed under the **MIT License** (`Copyright (c) 2023/2024 TracingInsights-Archive`). Requires preserving the copyright notice and permission notice in copies or substantial portions.
- **2025 & 2026 (`TracingInsights-Archive/2025`, `TracingInsights/2026`):** Licensed under the **Apache License 2.0**. Requires preserving the license text, copyright/attribution notices, and documenting any modifications to redistributed files.
- **Citation Metadata (`CITATION.cff`):**
  - Present in `2025` (Zenodo DOI `10.5281/zenodo.17312803`, `version: SINGP` — note its `abstract` text says *"Data up to 2025 Singapore Grand Prix"* even though the repository contains all 24 races through Abu Dhabi).
  - Present in `2026`.
- **Upstream Data Considerations:** Per `DATA_REFERENCE.md`, files aggregate data extracted via FastF1, Ergast/Jolpica, OpenF1, MultiViewer API, and F1 live timing. Downstream usage should retain TracingInsights repository attribution and respect non-commercial/educational project scope.
