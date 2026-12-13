# REBOUND — Final Data Engineering Report

## Summary

The pipeline turns TracingInsights Formula 1 timing and weather records into canonical lap tables, verified pit-stop events, event-level inputs, lap-sequence windows, and rollout arrays. All feature and target timing rules are explicit in the schema. The student owns all baseline and model code; this report contains no model scores.

The final table reports counts only. The 2025 evaluable field is a structural flag count used to define files and common evaluation membership; no 2025 target values, distributions, or performance statistics were inspected or summarized. The 2026 holdout was not opened.

## Final structural counts

| Season | Canonical laps | Clean laps | Pit candidates | Verified swaps | Eligible events | Evaluable events | Common eval | Common eval, no mandated limit | Sequence windows | Rollout events |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2023 | 24,422 | 19,466 | 962 | 833 | 433 | 391 | 349 | 324 | 13,818 | 384 |
| 2024 | 26,606 | 20,928 | 865 | 775 | 495 | 467 | 441 | 441 | 16,176 | 468 |
| 2025 | 26,692 | 20,848 | 897 | 700 | 425 | 400* | 375 | 354 | 15,826 | 399 |

`Common eval` requires both a true target-evaluable flag and inclusion in the rollout set. The no-limit sets omit any event in a race with non-null `mandated_stint_limit_laps`. `*` For 2025, this is the count of structural evaluability flags only, not a summary of target values.

The 2023 final evaluation set excludes 25 Qatar events; 2024 has no mandated-limit events in its common set; 2025 excludes 21 Qatar events. The full common event lists are saved in `data/manifests/common_eval_events_<season>.csv` and their sensitivity counterparts ending `_no_qatar.csv`.

## Phases completed

- **00–03 — Setup, source inventory, ingestion and normalization:** established the environment, recorded source checksums, and normalized the 2023–2025 development data.
- **04R and 04R.1 — Canonical lap quality and extraction rules:** added quality flags and backward-as-of weather; kept pre-pit and target-window requirements strict while allowing yellow-only pit-in/out laps. 2025 outputs were generated structurally.
- **05 — Event extraction:** separated pre-cutoff eligibility from future target evaluability and documented event provenance.
- **06 — 2023 exploratory analysis:** produced the report, executed notebook and figures; the 2024 comparison remained structural.
- **07 and 07.1 — Feature engineering:** built event inputs, 5-lap sequence windows, and rollout datasets. A single verified stop may occur at any of the five sequence gaps; position 5 supports the first post-stop target lap without using its lap time as input.
- **08 — Splits and reproducibility:** defined season/race splits and common evaluation sets, added schema-driven loaders, and implemented a 10-check leakage/integrity audit and staged pipeline.

## Rebuild verification

The complete pipeline ran in the listed order. The checksum stage verified downloaded development raw files only; it performed no download or raw write.

| Stage | Elapsed seconds |
|---|---:|
| Download manifest verification | 1.066 |
| Normalize | 26.144 |
| Clean | 334.677 |
| Extract | 19.763 |
| Features and evaluation manifests | 66.098 |
| Leakage audit | 15.575 |

Of the 23 pre-existing `data/processed/` files, 13 regenerated event/rejection tables and feature archives differed from the pre-run hashes; canonical lap tables, provenance, and all sample/event index files remained byte-identical. The snapshot retained hashes only, not copies of the previous generated files, so a cell-level comparison of those 13 files is unavailable. Repeating extraction and feature generation after the pipeline left all 23 processed-file hashes unchanged from their post-build values. The reported structural counts stayed the same.

The leakage audit passed all 10 checks. The full pytest suite passed: **52 passed**.

## Design decisions

- **D-001:** Recurrent models train on clean lap-level stint sequences; pit-stop events remain the headline evaluation target.
- **D-002:** Yellow flags on pit-in or out-lap do not reject an event because those laps are outside the target calculation; pre-pit and target-window laps must be fully green.
- **D-003:** A sequence may cross one verified pit stop at any gap; history features are known by the final history lap, while target context is known by target-lap start.

## Known limitations and interpretation notes

- Scheduled 2025 race distances could not be verified from source metadata, so race-progress features are omitted.
- Qatar 2023 had an 18-lap maximum per tyre set and Qatar 2025 had a 25-lap limit. Both races are retained, labeled in metadata, and excluded only in the documented no-limit sensitivity sets.
- Tyre age counts laps on a tyre set across sessions and starts at one on the fresh-set out-lap; it is not the age of only the current race stint.
- The yellow rule is localized: single-sector yellow on pit-in/out is permitted, while yellow on any pre-pit or target-window lap remains disqualifying. SC, VSC and red status remain disqualifying in the pit window.
- The Phase 06 descriptive robust noise sigma is 0.3147 s; its implied noise for the 3-lap versus 2-lap average target is 0.2873 s. This is a descriptive noise estimate, not a model score.
- Weather is joined backward-as-of. Sparse weather gaps remain in the source feed; they are not forward-filled.
- Some development-season download-manifest entries are explicitly marked unavailable. The audit checks SHA-256 for every downloaded development raw file and skips those unavailable entries.
- 2025 is reserved for the student's historical backtest. The engineering phase reports only structural counts and does not report its target distribution or performance.
- 2026 remains sealed and was not accessed.

## Student handover

Use `src/data/loaders.py` for `load_event_features`, `load_seq_windows`, `load_rollout`, and `get_split`. The modeling sequence is Phase 09 baselines, Phase 10 ridge regression, Phase 11 MLP, Phase 12 backpropagation checks, Phase 13 RNN, Phase 14 LSTM, Phase 15 evaluation, Phase 16 2025 backtest, and Phase 17 2026 final evaluation.
