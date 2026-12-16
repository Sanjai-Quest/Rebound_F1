# REBOUND: Formula 1 post-pit-stop pace prediction

REBOUND studies whether a driver's pace improves or worsens after a tyre replacement. The estimate can inform how strategists compare pit-stop timing and tyre choices, but it does not model the full race or predict finishing position.

Huber ridge beat the training-median baseline B1 on both unseen test seasons: 2025 (0.522 vs 0.664 s/lap, race-level bootstrap 95% CI for the MAE difference −0.193 to −0.094) and 2026 (0.491 vs 0.640 s/lap, CI −0.216 to −0.092). The 2026 test was the first under new car and tyre rules; model-v2 was trained on 2023–2025.

## Live demo

**App:** [reboundf1.streamlit.app](https://reboundf1.streamlit.app/)

| Desktop | Phone |
| --- | --- |
| ![REBOUND Pit Wall on desktop](app/screenshots/pit_wall_desktop.png) | ![REBOUND Pit Wall on a phone](app/screenshots/pit_wall_phone.png) |

## 2025 and 2026 results

| Model | 2025 exp2 MAE (s/lap) | 2026 model-v2 MAE (s/lap) |
| --- | ---: | ---: |
| Huber ridge | 0.522 | 0.491 |
| MLP | 0.528 | 0.489 |
| BL-RNN | 0.568 | 0.529 |
| BL-E2 | 0.569 | 0.532 |
| E1 event ridge | 0.619 | 0.613 |
| E2 event LSTM | 0.640 | 0.635 |
| RNN V4 rollout | 0.644 | 0.630 |
| LSTM V4 rollout | 0.648 | 0.641 |
| B1 | 0.664 | 0.640 |

## Method

The raw timing and weather inputs come from TracingInsights' [2023](https://github.com/TracingInsights/2023), [2024](https://github.com/TracingInsights/2024), [2025 archive](https://github.com/TracingInsights-Archive/2025), and [2026](https://github.com/TracingInsights/2026) repositories. The 2023 and 2024 data are distributed under MIT; the 2025 archive and 2026 repository are distributed under Apache-2.0. Attribute the data to TracingInsights contributors and follow the individual repository license terms when redistributing it.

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

Model development used 2023 and 2024 training rows; the last five 2024 races were held out for early stopping where applicable. The nine models were frozen as `model-v1.1` and scored once on 2025. The same nine-model recipe was trained on 2023–2025 as `model-v2` and scored once on 2026. RNN and LSTM ensemble members were rolled out separately and their predictions averaged, matching the earlier evaluations.

## Result protection

- The 2025 protocol was committed and tagged `prereg-2025` before backtest scoring.
- `model-v1.1` was not fit, scaled, retuned, reselected, or reweighted on 2025 rows. The pre-registered `model-v2` recipe included 2025 only in its planned final training.
- The project owner committed the one-shot predictions and SHA-256 before computing backtest metrics.
- The recurrent scorer was corrected under D-015 to score per seed, then average; the frozen weights were not changed.
- Phase 17 analysis reads 2025 outcomes only from the hash-verified predictions file. Context for its six examples comes from approved fields matched by event ID.
- The 2026 protocol was pushed under `prereg-2026` before download. The project owner ran the pipeline, one-shot scoring, and metrics; predictions and their SHA-256 were committed before metrics.
- The 2026 result is tagged `final-2026`. `final-2026.1` records the later test and audit bookkeeping fix; it did not change predictions, metrics, or the verdict.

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

See [Known limitations](reports/final_results.md#8-known-limitations) in the final report. The report also includes the model comparisons, the learning curve, fixed-rule example stops, and both test-season records.

## Project records

- [Final results](reports/final_results.md)
- [Decision log](docs/DECISIONS.md)
- [Progress](docs/PROGRESS.md)
