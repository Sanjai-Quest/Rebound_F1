# REBOUND: Formula 1 post-pit-stop pace prediction

REBOUND studies whether a driver's pace improves or worsens after a tyre replacement. The estimate can inform how strategists compare pit-stop timing and tyre choices, but it does not model the full race or predict finishing position.

On 375 eligible 2025 stops across 21 races, Huber ridge had an MAE of 0.522 s/lap, compared with 0.664 s/lap for the training-median baseline B1, a difference of -0.142 s/lap. The race-level bootstrap 95% confidence interval for the MAE difference was -0.193 to -0.094 s/lap. The corresponding mean absolute miss over the two-lap target window is about 1.04 s.

## 2025 results

| Model | MAE (s/lap) |
| --- | ---: |
| Huber ridge | 0.522 |
| MLP | 0.528 |
| BL-RNN | 0.568 |
| BL-E2 | 0.569 |
| E1 event ridge | 0.619 |
| E2 event LSTM | 0.640 |
| RNN V4 rollout | 0.644 |
| LSTM V4 rollout | 0.648 |
| B1 | 0.664 |

## Method

The raw timing and weather inputs come from TracingInsights' [2023](https://github.com/TracingInsights/2023), [2024](https://github.com/TracingInsights/2024), and [2025 archive](https://github.com/TracingInsights-Archive/2025) repositories. The 2023 and 2024 data are distributed under MIT; the 2025 archive is distributed under Apache-2.0. Attribute the data to TracingInsights contributors and follow the individual repository license terms when redistributing it.

An event is a tyre-replacement stop with two complete racing laps after the out-lap and three clean laps before pit-in. The target is the mean of the first two post-stop lap times minus the mean of the three pre-stop lap times, in seconds per lap. Negative values mean the driver was faster after the stop. Prediction is made at the end of the out-lap. Features are grouped as:

- Previous-stint pace and tyre information.
- Pit, out-lap, and race-position context.
- Race and circuit pace priors.
- Weather joined backward as-of the prediction time.

All models are NumPy/pandas implementations and run on CPU:

- **Huber ridge:** event-level features; headline model.
- **B1:** training-target median; reference baseline.
- **MLP:** one-hidden-layer event model.
- **E1 event ridge:** ridge regression over event-sequence features.
- **E2 event LSTM:** event-sequence model.
- **RNN V4 rollout:** recurrent two-lap rollout using the mean of the prior three laps as its reference.
- **LSTM V4 rollout:** LSTM two-lap rollout using the same reference.
- **BL-E2:** equal-weight blend of Huber ridge and E2.
- **BL-RNN:** equal-weight blend of Huber ridge and RNN V4.

Model development used 2023 and 2024 training rows; the last five 2024 races were held out for early stopping where applicable. The nine models were frozen as `model-v1.1` and scored once on 2025. RNN and LSTM ensemble members were rolled out separately and their predictions averaged, matching the 2024 evaluation. The 2026 season remains sealed.

## Result protection

- The 2025 protocol was committed and tagged `prereg-2025` before backtest scoring.
- No model was fit, scaled, retuned, reselected, or reweighted on 2025 rows.
- The project owner committed the one-shot predictions and SHA-256 before computing backtest metrics.
- The recurrent scorer was corrected under D-015 to score per seed, then average; the frozen weights were not changed.
- Phase 17 analysis reads 2025 outcomes only from the hash-verified predictions file. Context for its six examples comes from approved fields matched by event ID.

## Reproduce

Use Python 3.12 and the packages pinned in `requirements.txt`:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Rebuild the development data only:

```powershell
python run_pipeline.py --stages normalize clean extract features --seasons 2023 2024
```

The pipeline leaves `data/raw/` unchanged. The model-training command uses 2023/2024 development data and writes model outputs; do not run it on the frozen backtest checkout:

```powershell
python experiments\run_phase15.py
```

Run tests and the integrity audit:

```powershell
python -m pytest -q
python src\validation\audit.py
```

The Phase 16 commands below document the original one-shot protocol. Run them only in a pre-backtest checkout where the prediction file does not exist. The scorer refuses to overwrite an existing prediction file; metrics require the predictions and checksum to be committed and unchanged.

```powershell
python experiments\run_phase16.py --score-season 2025 --models models\exp2
git add results\phase16_predictions_2025.csv results\phase16_predictions_2025.sha256 reports\phase16_run_log.md
git commit -m "Phase 16: commit one-shot predictions"
python experiments\run_phase16.py --metrics 2025
```

## Repository layout

- `configs/`: feature schema, race flags, and split definitions.
- `data/raw/`: immutable downloaded source files.
- `data/interim/`: normalized source tables.
- `data/processed/`: canonical laps, event features, sequence windows, and rollout inputs.
- `data/manifests/`: checksums, evaluation event lists, and pipeline metadata.
- `docs/`: phase prompts, project decisions, and progress.
- `experiments/`: reproducible analysis and training runners.
- `models/`: saved model implementations and frozen experiment weights.
- `notebooks/`: exploratory notebooks.
- `reports/`: final results, diagnostics, audit reports, and figures.
- `src/data/`: data normalization, cleaning, event extraction, features, and loaders.
- `src/models/`: NumPy model and evaluation code.
- `src/validation/`: leakage and integrity checks.
- `tests/`: focused regression and data-integrity tests.

## Limitations

See [Known limitations](reports/final_results.md#7-known-limitations) in the final report. The report also includes the full model comparison, the learning curve, the fixed-rule example stops, and the 2025 scoring record.

## Project records

- [Final results](reports/final_results.md)
- [Decision log](docs/DECISIONS.md)
- [Progress](docs/PROGRESS.md)
