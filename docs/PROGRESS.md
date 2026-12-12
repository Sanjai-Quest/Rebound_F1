# REBOUND — Implementation Progress

## Current Status

- **Current Phase:** Phase 05 — Pit-Stop Event Extraction and Target Construction (**Complete**)
- **Next Phase:** Phase 06 — Feature Engineering (Pre-Cutoff Anti-Leakage Features) (Pending)
- **Last Updated:** 2026-12-12

---

## Phase Checklist

| Phase | Description | Status | Notes |
| :--- | :--- | :--- | :--- |
| **Phase 00** | Workspace inspection, `.venv` setup, dependency installation, Git setup, directory layout, and baseline documentation | Complete | Verified Python `3.12.10` and all 7 core packages |
| **Phase 01** | Repository inspection, file discovery, schema comparison (2023–2025), sufficiency audit, and machine-readable inventory | Complete | Audited 4 repos (`2,643` inventory rows); 2026 payloads untouched |
| **Phase 02** | Selective raw data acquisition (`2023–2025` raw + `2026` holdout), SHA-256 manifest, atomic writes, and downloader tests | Complete | `896` valid files (`32.44 MiB`), `0` failures, `5/5` tests passing |
| **Phase 03** | JSON parsing adapters, canonical schema normalization (`2023–2025` only), data dictionary, and normalization verification | Complete | `77,720` laps normalized (`0` dropped, `0` dups); `10/10` tests passing |
| **Phase 04** | Standalone data quality & cleaning report | Skipped | Not executed separately; quality checks integrated inline in Phase 05 |
| **Phase 05** | Pit-stop event extraction, eligibility vs. evaluability separation, target construction, provenance, and tests | Complete | `2023`: `380`/`418` evaluable; `2024`: `454`/`481` evaluable; `2025` reserved; `18/18` tests passing |

---

## Phase 05 Summary

### Deliverables Produced & Verified

- [extract_events.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/src/data/extract_events.py) — Chronological pit-stop/stint detector, verified tyre-change validator, pre-cutoff eligibility vs. post-cutoff target evaluability separation, `target_pace_delta` computation, and `2026` guard.
- [rebound_events_2023.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/rebound_events_2023.csv) (`418` prediction-eligible events, `380` target-evaluable, `962` candidates, `833` verified swaps, `544` pre-cutoff rejections).
- [rebound_events_2024.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/rebound_events_2024.csv) (`481` prediction-eligible events, `454` target-evaluable, `865` candidates, `775` verified swaps, `384` pre-cutoff rejections).
- [rebound_events_2025.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/rebound_events_2025.csv) — Structurally generated (`29` columns) and reserved for historical backtesting without inspecting outcomes.
- [rejected_events.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/rejected_events.csv) & [event_provenance.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/event_provenance.csv) — Full rejection reasons and per-lap provenance (`0` duplicate `event_id`s).
- [event_extraction_report.md](file:///C:/Users/mitsu/Downloads/F!-Rebound/reports/event_extraction_report.md) & [test_extract_events.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/tests/test_extract_events.py) (`18/18` total project tests passing).

---

## Phase 03 Summary

- Normalized `77,720` laps (`2023–2025`) with `0` dropped rows and `0` duplicate keys; see [normalization_report.md](file:///C:/Users/mitsu/Downloads/F!-Rebound/reports/normalization_report.md) and [data_dictionary.md](file:///C:/Users/mitsu/Downloads/F!-Rebound/reports/data_dictionary.md).

## Phase 02 Summary

- Acquired `896` verified JSON files (`23.92 MiB` raw `2023–2025` + `8.52 MiB` holdout `2026`) with `0` failures and `0` SHA-256 mismatches; see [download_report.md](file:///C:/Users/mitsu/Downloads/F!-Rebound/reports/download_report.md).

## Phase 01 Summary

- Audited `TracingInsights/2023`, `TracingInsights/2024`, `TracingInsights-Archive/2025`, and `TracingInsights/2026` (`2,643` inventory rows); see [repository_audit.md](file:///C:/Users/mitsu/Downloads/F!-Rebound/reports/repository_audit.md).

## Phase 00 Summary

- Python `3.12.10` `.venv` verified with `numpy==2.5.5`, `pandas==3.1.2`, `matplotlib==3.11.2`, `requests==2.34.2`, `jupyter==1.1.1`, `ipykernel==7.4.0`, `pytest==9.2.0`.
