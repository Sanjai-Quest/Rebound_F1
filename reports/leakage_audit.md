# REBOUND Leakage and Integrity Audit

| Check | Result | Detail |
|---|---|---|
| 1. Split and fold race disjointness | PASS | All experiment and CV race sets are disjoint. |
| 2. Target columns excluded from inputs | PASS | No target-block names appear in schema, loader X, or npz feature names. |
| 3. Feature and schema column order | PASS | Event, sequence and rollout feature orders match the schema in all seasons. |
| 4. Event identifier referential integrity | PASS | All event, rollout and common-evaluation identifiers resolve within season. |
| 5. Sequence timing and pit-jump integrity | PASS | All 45820 sequence windows pass history timing, pit-jump and target-lap checks. |
| 6. Rollout cutoff and future-time integrity | PASS | All 1251 included rollout histories end before pit-in, and step-2 contexts recompute from out-lap data only. |
| 7. Previous-season circuit priors | PASS | 20 sampled 2024 event rows match circuit priors recomputed from 2023 events only. |
| 8. Time-bounded race context | PASS | 20 sampled 2024 events use only same-race targets completed before prediction time. |
| 9. Sealed holdout access guards | PASS | Logged holdout access is authorized and after prereg-2026. Sealed-path references are limited to explicitly guarded pipeline code and manifests.; Holdout access log: 1 entry; prereg-2026=2026-12-15T11:08:22+00:00; 2026-12-15T14:16:57.928892+00:00: python run_pipeline.py --stages normalize clean extract features --seasons 2026 --authorize-holdout |
| 10. Raw SHA-256 integrity | PASS | All 776 downloaded raw files for 2023-2025 match SHA-256; 53 explicitly unavailable entries skipped; sealed 2026 excluded. |
