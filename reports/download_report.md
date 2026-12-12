# REBOUND Phase 02 — Automated Data Acquisition Report

**Execution Date:** 2026-12-12  
**Downloader:** [download.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/src/data/download.py)  
**Configuration:** [download_config.json](file:///C:/Users/mitsu/Downloads/F!-Rebound/configs/download_config.json)  
**Download Manifest:** [download_manifest.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/manifests/download_manifest.csv) (`944` rows)  
**Automated Tests:** [test_download.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/tests/test_download.py) (`5/5` passing via `pytest`)

---

## 1. Execution Sequence & Strategy Verification

1. **Unit Verification:** Ran `pytest` (`5` tests covering lap strategy selection, holdout routing, JSON/ownership validation, atomic writes, retry/backoff, and resume skip logic).
2. **Initial Pilot (`2023 Bahrain Grand Prix`):** Downloaded `5` files (`drivers.json`, `rcm.json`, `session_info.json`, `session_laptimes.json`, `weather.json`; `343,841` bytes), verified `1,056` laps across `20` drivers, `161` weather samples, `73` race control messages, `Meeting.Name == "Bahrain Grand Prix"`, `Type == "Race"`, and SHA-256 checksums.
3. **Development Expansion (`2023–2025` -> `data/raw/`):** Executed `--all-dev --max-workers 8`. The `5` previously validated `2023 Bahrain Grand Prix` files were cleanly skipped (`skipped_validated`), confirming resume behavior.
4. **Holdout Acquisition (`2026` -> `data/holdout/2026/`):** Executed `--seasons 2026 --max-workers 8`. Only structural JSON integrity, byte size, required keys, and session/season metadata were validated; no `2026` prediction targets or performance distributions were computed or inspected.

### Lap Representation Strategy (`prefer_session_else_driver`)

- **`2023`, `2024`, `2026`:** Combined `session_laptimes.json` is verified and available (`22/22`, `24/24`, `23/23`), so individual `<DRV>/laptimes.json` files were **not** downloaded (no duplicate lap storage).
- **`2025`:** `session_laptimes.json` and `session_info.json` are unavailable upstream (`0/24`), so the downloader recorded `48` `unavailable` rows in the manifest and automatically fell back to downloading all `479` verified `<DRV>/laptimes.json` files.

---

## 2. Acquisition Summary by Season

| Season | Target Directory | Races Covered | Valid Files on Disk | Unavailable (Upstream) | Failed | Retries (`>0`) | Storage (Bytes) | Storage (MiB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **2023** | `data/raw/2023/` | 22 | 110 *(105 downloaded, 5 skipped)* | 0 | 0 | 0 | 7,824,251 | 7.46 MiB |
| **2024** | `data/raw/2024/` | 24 | 120 | 0 | 0 | 0 | 8,506,048 | 8.11 MiB |
| **2025** | `data/raw/2025/` | 24 | 551 *(479 driver laps + 72 session)* | 48 *(24 `session_laptimes`, 24 `session_info`)* | 0 | 0 | 8,753,521 | 8.35 MiB |
| **2026** | `data/holdout/2026/` | 23 | 115 | 0 | 0 | 0 | 8,932,245 | 8.52 MiB |
| **Total** | `data/raw/` + `data/holdout/` | **93** | **896** | **48** | **0** | **0** | **34,016,065** | **32.44 MiB** |

- **Development Raw Subtotal (`2023–2025`):** `70` races, `781` files, `25,083,820` bytes (`23.92 MiB`).
- **Holdout Subtotal (`2026`):** `23` races, `115` files, `8,932,245` bytes (`8.52 MiB`).
- **Post-Download Integrity Audit:** Re-verified every `896` local files against `file_size` and `sha256` recorded in `download_manifest.csv` (`0` mismatches).
- **Failed Downloads:** `0` (`data/manifests/failed_downloads.log` was not created because no failures occurred).

---

## 3. Incomplete Coverage & Upstream Notes

- **2025 Missing Session Aggregates:** All `24` races in `TracingInsights-Archive/2025` lack `session_laptimes.json` and `session_info.json` (documented as `unavailable`, never fabricated). Per-driver `laptimes.json`, `weather.json`, `drivers.json`, and `rcm.json` are `100%` present.
- **Season Calendar / Grid Counts (Consistent with Phase 01 Audit):**
  - `2023`: `22` races (`Emilia Romagna GP` cancelled; `Chinese GP` absent); `Qatar` & `Singapore` have `19` drivers.
  - `2024`: `24` races; `Australian` & `São Paulo` have `19` drivers.
  - `2025`: `24` races; `Spanish GP` has `19` drivers (`479` driver lap files total).
  - `2026`: `23` races (`Saudi Arabian GP` and `Emilia Romagna GP` absent in repo; `Barcelona GP` present alongside `Spanish GP`); `Australian` & `São Paulo` have `21` drivers (`22`-car grid baseline).
- **Exclusions Enforced:** Zero files were downloaded from `Practice*`, `Qualifying`, `Sprint*`, `Pre-Season Testing*`, `radio/`, `images/`, or `*_tel.json`, keeping total storage at `32.44 MiB` vs. `~55+ GiB` of full repository histories.
