# REBOUND â€” Formula 1 Post-Pit-Stop Pace Prediction

**Current status:** data pipeline complete; models in progress.

REBOUND prepares leak-free Formula 1 datasets for studying the pace change after a tyre replacement. Model implementations belong to the student.

## Prediction target

The target is the mean lap time of the first two complete racing laps after the pit out-lap, minus the mean of the last three complete racing laps before pit-in. It is measured in seconds; a negative value means the post-stop laps were faster. The prediction cutoff is the end of the out-lap, so features use only information available by that time.

## Season roles and sealed data

| Season | Role |
|---|---|
| 2023 | Initial training and exploratory analysis |
| 2024 | Development validation |
| 2025 | Historical backtest, evaluated once per frozen model |
| 2026 | Final holdout, sealed and not used by the engineering pipeline |

Split definitions and the leave-one-race-out 2023 folds are in [configs/split_manifest.json](configs/split_manifest.json). The same event lists are used to compare models; the no-Qatar lists support the mandated-stint-limit sensitivity check.

## Data sources and attribution

Raw timing, weather and race information comes from the TracingInsights Formula 1 data repositories. The 2023 and 2024 datasets are distributed under MIT; the 2025 and 2026 TracingInsights datasets are distributed under Apache-2.0. Attribution: **TracingInsights contributors**, including the [2023](https://github.com/TracingInsights/2023), [2024](https://github.com/TracingInsights/2024), [2025 archive](https://github.com/TracingInsights-Archive/2025), and [2026](https://github.com/TracingInsights/2026) data repositories. Consult each source repository's license and attribution terms when redistributing data. The 2026 dataset remains sealed and was not opened during this work.

## Rebuild and verify

Use Python with the packages in `requirements.txt`:

```powershell
python run_pipeline.py --stages all
python run_pipeline.py --stages normalize clean extract features audit
python run_pipeline.py --stages features --seasons 2024
pytest
```

The `download` stage verifies the checksums of already-present development-season raw files; it does not download or write raw data. The pipeline does not process 2026 by default. A future explicit `--authorize-holdout` request is logged, but holdout data must remain unopened during development. Audit results are written to [reports/leakage_audit.md](reports/leakage_audit.md).

## Data and project layout

- `configs/`: schema, race flags and frozen split definitions.
- `data/raw/`: immutable development-season inputs.
- `data/interim/`: normalized source tables.
- `data/processed/`: canonical laps, event features, sequence windows and rollout arrays.
- `data/manifests/`: checksums, common-evaluation event lists and pipeline metadata.
- `docs/`: project decisions and phase progress.
- `notebooks/`: executed exploratory analysis.
- `reports/`: EDA, feature engineering, final data summary and audit results.
- `src/data/`: normalization, cleaning, extraction, feature builders and data-only loaders.
- `src/validation/`: split manifests and leakage/integrity audit.
- `tests/`: focused regression, loader and audit tests.

Models (baselines, ridge, MLP, RNN, LSTM) are implemented in NumPy from Phase 09 onwards (D-004). Data pipeline: complete. Models: in progress.
