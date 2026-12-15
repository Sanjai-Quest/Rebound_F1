# Phase 18: 2026 final test

## Official result

**Huber ridge beat B1 on 2026: the 95% CI of the MAE difference is entirely below zero.**

| model | MAE (s/lap) |
| --- | --- |
| Huber ridge | 0.491 |
| B1 | 0.640 |
| MAE(Huber) − MAE(B1) | -0.149 |

MAE difference 95% race-level bootstrap CI: [-0.216, -0.092] s/lap (2,000 resamples, seed 0).

## Secondary results

### 1. All nine model-v2 models

| rank | model | n | MAE (s/lap) | MAE CI low (s/lap) | MAE CI high (s/lap) | RMSE (s/lap) | Median AE (s/lap) | Mean bias (s/lap) | Share within 0.25 s/lap | Share within 0.5 s/lap | Share within 1.0 s/lap | Prediction SD (s/lap) | Actual SD (s/lap) | Pearson r |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | MLP | 254 | 0.489 | 0.417 | 0.590 | 0.734 | 0.353 | 0.023 | 0.382 | 0.626 | 0.902 | 0.530 | 0.893 | 0.568 |
| 2 | Huber ridge | 254 | 0.491 | 0.421 | 0.594 | 0.732 | 0.355 | 0.009 | 0.343 | 0.634 | 0.906 | 0.549 | 0.893 | 0.571 |
| 3 | BL-RNN | 254 | 0.529 | 0.449 | 0.634 | 0.772 | 0.421 | 0.087 | 0.335 | 0.587 | 0.890 | 0.295 | 0.893 | 0.556 |
| 4 | BL-E2 | 254 | 0.532 | 0.452 | 0.636 | 0.782 | 0.412 | 0.070 | 0.315 | 0.583 | 0.898 | 0.320 | 0.893 | 0.509 |
| 5 | E1 event ridge | 254 | 0.613 | 0.511 | 0.730 | 0.858 | 0.504 | 0.072 | 0.311 | 0.500 | 0.815 | 0.363 | 0.893 | 0.301 |
| 6 | RNN V4 rollout | 254 | 0.630 | 0.522 | 0.751 | 0.904 | 0.460 | 0.164 | 0.303 | 0.531 | 0.783 | 0.147 | 0.893 | 0.096 |
| 7 | E2 event LSTM | 254 | 0.635 | 0.524 | 0.758 | 0.913 | 0.456 | 0.131 | 0.315 | 0.528 | 0.803 | 0.213 | 0.893 | 0.059 |
| 8 | B1 | 254 | 0.640 | 0.546 | 0.758 | 0.907 | 0.492 | 0.172 | 0.280 | 0.504 | 0.795 | 0.000 | 0.893 | 0.000 |
| 9 | LSTM V4 rollout | 254 | 0.641 | 0.527 | 0.770 | 0.912 | 0.491 | 0.191 | 0.276 | 0.504 | 0.787 | 0.209 | 0.893 | 0.113 |

Shares are fractions of events; bias is prediction minus actual. MAE CIs resample complete races.

### 2. model-v1.1 on the same 2026 events

| rank | model | n | MAE (s/lap) | MAE CI low (s/lap) | MAE CI high (s/lap) | RMSE (s/lap) | Median AE (s/lap) | Mean bias (s/lap) | Share within 0.25 s/lap | Share within 0.5 s/lap | Share within 1.0 s/lap | Prediction SD (s/lap) | Actual SD (s/lap) | Pearson r |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Huber ridge | 254 | 0.485 | 0.411 | 0.593 | 0.727 | 0.336 | 0.001 | 0.390 | 0.622 | 0.906 | 0.473 | 0.893 | 0.580 |
| 2 | MLP | 254 | 0.487 | 0.417 | 0.595 | 0.735 | 0.359 | -0.030 | 0.386 | 0.622 | 0.913 | 0.507 | 0.893 | 0.566 |
| 3 | BL-E2 | 254 | 0.540 | 0.462 | 0.641 | 0.787 | 0.425 | 0.060 | 0.335 | 0.579 | 0.878 | 0.254 | 0.893 | 0.536 |
| 4 | BL-RNN | 254 | 0.550 | 0.464 | 0.660 | 0.786 | 0.428 | 0.122 | 0.335 | 0.571 | 0.870 | 0.259 | 0.893 | 0.560 |
| 5 | E2 event LSTM | 254 | 0.634 | 0.534 | 0.747 | 0.909 | 0.466 | 0.119 | 0.283 | 0.539 | 0.803 | 0.122 | 0.893 | -0.017 |
| 6 | E1 event ridge | 254 | 0.636 | 0.528 | 0.762 | 0.867 | 0.544 | 0.084 | 0.276 | 0.480 | 0.799 | 0.357 | 0.893 | 0.278 |
| 7 | B1 | 254 | 0.639 | 0.545 | 0.756 | 0.906 | 0.488 | 0.163 | 0.272 | 0.504 | 0.803 | 0.000 | 0.893 | -0.000 |
| 8 | RNN V4 rollout | 254 | 0.660 | 0.541 | 0.793 | 0.926 | 0.526 | 0.243 | 0.299 | 0.480 | 0.776 | 0.184 | 0.893 | 0.086 |
| 9 | LSTM V4 rollout | 254 | 0.686 | 0.559 | 0.830 | 0.949 | 0.575 | 0.306 | 0.283 | 0.461 | 0.776 | 0.213 | 0.893 | 0.083 |

Paired race-bootstrap CI for MAE(model-v2 Huber) − MAE(model-v1.1 Huber): 0.007 s/lap [-0.010, 0.022] (2,000 resamples, seed 0).

![Model comparison](figures/phase18_model_comparison.png)

### 3. Side-by-side MAE

| model | 2024 Setup B MAE (s) | 2025 exp2 MAE (s) | 2026 model-v2 MAE (s) |
| --- | --- | --- | --- |
| Huber ridge | 0.518 | 0.522 | 0.491 |
| B1 | 0.639 | 0.664 | 0.640 |
| MLP | 0.552 | 0.528 | 0.489 |
| E1 event ridge | 0.588 | 0.619 | 0.613 |
| E2 event LSTM | 0.622 | 0.640 | 0.635 |
| RNN V4 rollout | 0.672 | 0.644 | 0.630 |
| LSTM V4 rollout | 0.748 | 0.648 | 0.641 |
| BL-E2 | 0.552 | 0.569 | 0.532 |
| BL-RNN | 0.563 | 0.568 | 0.529 |

2024 values are Setup B; 2025 values are the committed Phase 16 exp2 predictions; 2026 values use model-v2.

### 4. Per-race MAE

| race_id | n | Huber MAE (s/lap) | B1 MAE (s/lap) | E2 MAE (s/lap) |
| --- | --- | --- | --- | --- |
| 2026_abu_dhabi_grand_prix | 21 | 0.375 | 0.521 | 0.495 |
| 2026_australian_grand_prix | 6 | 1.522 | 1.529 | 1.460 |
| 2026_austrian_grand_prix | 29 | 0.340 | 0.396 | 0.349 |
| 2026_azerbaijan_grand_prix | 1 | 0.625 | 0.104 | 0.152 |
| 2026_bahrain_grand_prix | 10 | 0.594 | 0.729 | 0.664 |
| 2026_barcelona_grand_prix | 29 | 0.451 | 0.801 | 0.926 |
| 2026_belgian_grand_prix | 4 | 0.504 | 1.464 | 1.229 |
| 2026_british_grand_prix | 8 | 0.395 | 0.539 | 0.538 |
| 2026_canadian_grand_prix | 1 | 1.759 | 2.253 | 2.082 |
| 2026_chinese_grand_prix | 2 | 0.379 | 1.019 | 0.648 |
| 2026_dutch_grand_prix | 7 | 0.549 | 0.472 | 0.355 |
| 2026_hungarian_grand_prix | 22 | 0.464 | 0.636 | 0.636 |
| 2026_italian_grand_prix | 1 | 0.458 | 0.652 | 0.165 |
| 2026_japanese_grand_prix | 4 | 0.337 | 0.663 | 0.689 |
| 2026_mexico_city_grand_prix | 14 | 0.264 | 0.366 | 0.453 |
| 2026_miami_grand_prix | 14 | 0.473 | 0.475 | 0.452 |
| 2026_monaco_grand_prix | 10 | 0.923 | 0.977 | 0.997 |
| 2026_qatar_grand_prix | 20 | 0.452 | 0.514 | 0.540 |
| 2026_sao_paulo_grand_prix | 15 | 0.648 | 0.759 | 0.747 |
| 2026_singapore_grand_prix | 7 | 0.407 | 0.560 | 0.541 |
| 2026_spanish_grand_prix | 10 | 0.651 | 0.895 | 0.900 |
| 2026_united_states_grand_prix | 19 | 0.373 | 0.485 | 0.468 |

![Per-race MAE](figures/phase18_per_race_mae.png)

### 5. Target level and model bias

| season | n | mean target delta (s/lap) |
| --- | --- | --- |
| 2023 | 349 | -1.369 |
| 2024 | 441 | -1.516 |
| 2025 | 375 | -1.377 |
| 2026 | 254 | -1.554 |
| 2023-2025 pooled | 1165 | -1.427 |

| Model set | model | Mean bias (s/lap) |
| --- | --- | --- |
| model-v2 | MLP | 0.023 |
| model-v2 | Huber ridge | 0.009 |
| model-v2 | BL-RNN | 0.087 |
| model-v2 | BL-E2 | 0.070 |
| model-v2 | E1 event ridge | 0.072 |
| model-v2 | RNN V4 rollout | 0.164 |
| model-v2 | E2 event LSTM | 0.131 |
| model-v2 | B1 | 0.172 |
| model-v2 | LSTM V4 rollout | 0.191 |
| model-v1.1 | Huber ridge | 0.001 |
| model-v1.1 | MLP | -0.030 |
| model-v1.1 | BL-E2 | 0.060 |
| model-v1.1 | BL-RNN | 0.122 |
| model-v1.1 | E2 event LSTM | 0.119 |
| model-v1.1 | E1 event ridge | 0.084 |
| model-v1.1 | B1 | 0.163 |
| model-v1.1 | RNN V4 rollout | 0.243 |
| model-v1.1 | LSTM V4 rollout | 0.306 |

### 6. Huber calibration and largest errors

| decile | n | mean_predicted_s | mean_actual_s |
| --- | --- | --- | --- |
| 1 | 26 | -2.725 | -2.667 |
| 2 | 25 | -2.049 | -2.037 |
| 3 | 26 | -1.778 | -1.839 |
| 4 | 25 | -1.611 | -1.522 |
| 5 | 25 | -1.488 | -1.303 |
| 6 | 26 | -1.391 | -1.651 |
| 7 | 25 | -1.294 | -1.338 |
| 8 | 26 | -1.182 | -1.085 |
| 9 | 25 | -1.067 | -1.191 |
| 10 | 25 | -0.830 | -0.867 |

![Huber calibration](figures/phase18_calibration.png)

| race | driver | laps | Actual (s/lap) | Predicted (s/lap) | Absolute error (s/lap) | Recorded context |
| --- | --- | --- | --- | --- | --- | --- |
| Australian Grand Prix | SAI | 45-46 | 5.201 | -1.199 | 6.399 | Possible context in recorded features: old tyre age 12 laps; MEDIUM->SOFT transition; out-lap +6.2 s vs prior mean. |
| Sao Paulo Grand Prix | LIN | 45-46 | 0.794 | -1.612 | 2.406 | Possible context in recorded features: old tyre age 29 laps; SOFT->SOFT transition; out-lap +20.9 s vs prior mean. |
| Sao Paulo Grand Prix | HUL | 44-45 | 0.302 | -1.603 | 1.904 | Possible context in recorded features: old tyre age 28 laps; SOFT->SOFT transition; out-lap +21.2 s vs prior mean. |
| Spanish Grand Prix | SAI | 31-32 | -0.773 | -2.677 | 1.904 | Possible context in recorded features: old tyre age 8 laps; MEDIUM->HARD transition; out-lap +21.5 s vs prior mean. |
| Canadian Grand Prix | PIA | 12-13 | 0.871 | -0.887 | 1.759 | Possible context in recorded features: old tyre age 11 laps; MEDIUM->MEDIUM transition; pit window flagged yellow; out-lap +6.3 s vs prior mean. |
| Miami Grand Prix | BOT | 21-22 | -0.264 | -1.804 | 1.540 | Possible context in recorded features: old tyre age 15 laps; SOFT->MEDIUM transition; out-lap +14.5 s vs prior mean. |
| Abu Dhabi Grand Prix | HUL | 20-21 | -0.134 | -1.633 | 1.499 | Possible context in recorded features: old tyre age 20 laps; SOFT->MEDIUM transition; out-lap +19.9 s vs prior mean. |
| Bahrain Grand Prix | PIA | 33-34 | -3.079 | -1.589 | 1.490 | Possible context in recorded features: old tyre age 24 laps; HARD->HARD transition; out-lap +17.0 s vs prior mean. |
| Qatar Grand Prix | BOT | 30-31 | -0.700 | -2.178 | 1.477 | Possible context in recorded features: old tyre age 21 laps; HARD->HARD transition; out-lap +22.5 s vs prior mean. |
| Barcelona Grand Prix | HAD | 15-16 | -2.840 | -1.367 | 1.473 | Possible context in recorded features: old tyre age 15 laps; MEDIUM->HARD transition; out-lap +17.1 s vs prior mean. |

Context notes use recorded tyre, compound, pit-window and out-lap features only; they do not infer unrecorded causes.

### 7. Race-time reading

Huber ridge MAE is 0.491 s/lap. Across the two-lap target window, that is approximately 0.98 s of time-gain error.

![Huber residual distribution](figures/phase18_huber_residuals.png)

## Sensitivity, labelled "sensitivity, not the official result"

### Without Monaco: sensitivity, not the official result

Removed race IDs: 2026_monaco_grand_prix.

Huber ridge MAE 0.474 s/lap; B1 MAE 0.626 s/lap; difference -0.153 [-0.223, -0.094] s/lap.

| rank | model | n | MAE (s/lap) | MAE CI low (s/lap) | MAE CI high (s/lap) |
| --- | --- | --- | --- | --- | --- |
| 1 | MLP | 244 | 0.472 | 0.405 | 0.567 |
| 2 | Huber ridge | 244 | 0.474 | 0.410 | 0.571 |
| 3 | BL-RNN | 244 | 0.513 | 0.437 | 0.611 |
| 4 | BL-E2 | 244 | 0.516 | 0.439 | 0.612 |
| 5 | E1 event ridge | 244 | 0.594 | 0.500 | 0.705 |
| 6 | RNN V4 rollout | 244 | 0.616 | 0.511 | 0.737 |
| 7 | E2 event LSTM | 244 | 0.620 | 0.512 | 0.747 |
| 8 | B1 | 244 | 0.626 | 0.535 | 0.741 |
| 9 | LSTM V4 rollout | 244 | 0.627 | 0.516 | 0.757 |

### Without races flagged for a mandated stint limit or mandatory-stop rule: sensitivity, not the official result

Removed race IDs: 2026_qatar_grand_prix.

Huber ridge MAE 0.495 s/lap; B1 MAE 0.651 s/lap; difference -0.156 [-0.231, -0.096] s/lap.

| rank | model | n | MAE (s/lap) | MAE CI low (s/lap) | MAE CI high (s/lap) |
| --- | --- | --- | --- | --- | --- |
| 1 | MLP | 234 | 0.492 | 0.417 | 0.605 |
| 2 | Huber ridge | 234 | 0.495 | 0.421 | 0.610 |
| 3 | BL-RNN | 234 | 0.534 | 0.447 | 0.651 |
| 4 | BL-E2 | 234 | 0.539 | 0.451 | 0.654 |
| 5 | E1 event ridge | 234 | 0.610 | 0.506 | 0.740 |
| 6 | RNN V4 rollout | 234 | 0.636 | 0.525 | 0.771 |
| 7 | E2 event LSTM | 234 | 0.643 | 0.528 | 0.779 |
| 8 | LSTM V4 rollout | 234 | 0.649 | 0.531 | 0.788 |
| 9 | B1 | 234 | 0.651 | 0.554 | 0.774 |
