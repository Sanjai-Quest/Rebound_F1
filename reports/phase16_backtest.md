# Phase 16: 2025 backtest metrics

## Official result

**Huber ridge beat B1 on 2025: the 95% CI of the MAE difference is entirely below zero.**

| model | MAE (s) | 95% race-bootstrap CI (s) |
| --- | --- | --- |
| Huber ridge | 0.522 | [0.466, 0.590] |
| B1 | 0.664 | [0.585, 0.764] |
| MAE(Huber) − MAE(B1) | -0.142 | [-0.193, -0.094] |

All CIs use 2,000 race-level bootstrap repetitions with seed 0.

## Secondary results

### Nine-model metrics

| rank | model | n | MAE (s) | MAE CI low (s) | MAE CI high (s) | RMSE (s) | Median AE (s) | Bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Huber ridge | 375 | 0.522 | 0.466 | 0.590 | 0.654 | 0.433 | -0.066 |
| 2 | MLP | 375 | 0.528 | 0.464 | 0.608 | 0.672 | 0.435 | -0.125 |
| 3 | BL-RNN | 375 | 0.568 | 0.497 | 0.655 | 0.714 | 0.469 | -0.013 |
| 4 | BL-E2 | 375 | 0.569 | 0.501 | 0.656 | 0.711 | 0.460 | -0.063 |
| 5 | E1 event ridge | 375 | 0.619 | 0.513 | 0.750 | 0.807 | 0.490 | -0.090 |
| 6 | E2 event LSTM | 375 | 0.640 | 0.559 | 0.744 | 0.809 | 0.552 | -0.060 |
| 7 | RNN V4 rollout | 375 | 0.644 | 0.556 | 0.752 | 0.819 | 0.533 | 0.039 |
| 8 | LSTM V4 rollout | 375 | 0.648 | 0.557 | 0.755 | 0.831 | 0.534 | 0.096 |
| 9 | B1 | 375 | 0.664 | 0.585 | 0.764 | 0.834 | 0.553 | -0.014 |

MAE confidence intervals resample complete races. Median AE and bias are seconds per lap; positive bias means predictions exceed actual target deltas.

### 2024 Setup B vs current season

| model | 2024 Setup B MAE (s) | 2025 exp2 MAE (s) | change (s) |
| --- | --- | --- | --- |
| Huber ridge | 0.518 | 0.522 | 0.004 |
| B1 | 0.639 | 0.664 | 0.025 |
| MLP | 0.552 | 0.528 | -0.024 |
| E1 event ridge | 0.588 | 0.619 | 0.031 |
| E2 event LSTM | 0.622 | 0.640 | 0.019 |
| RNN V4 rollout | 0.672 | 0.644 | -0.028 |
| LSTM V4 rollout | 0.748 | 0.648 | -0.099 |
| BL-E2 | 0.552 | 0.569 | 0.016 |
| BL-RNN | 0.563 | 0.568 | 0.005 |

![2024 and 2025 MAE with confidence intervals](figures/phase16_mae_comparison.png)

### Per-race MAE

| race_id | n | Huber MAE (s) | B1 MAE (s) | E2 MAE (s) |
| --- | --- | --- | --- | --- |
| 2025_abu_dhabi_grand_prix | 20 | 0.595 | 0.941 | 0.873 |
| 2025_austrian_grand_prix | 25 | 0.430 | 0.524 | 0.528 |
| 2025_azerbaijan_grand_prix | 12 | 0.591 | 0.657 | 0.681 |
| 2025_bahrain_grand_prix | 21 | 0.409 | 0.645 | 0.614 |
| 2025_belgian_grand_prix | 1 | 0.417 | 0.272 | 0.216 |
| 2025_canadian_grand_prix | 21 | 0.435 | 0.699 | 0.649 |
| 2025_chinese_grand_prix | 20 | 0.501 | 0.658 | 0.627 |
| 2025_dutch_grand_prix | 2 | 0.526 | 0.311 | 0.308 |
| 2025_emilia_romagna_grand_prix | 9 | 0.502 | 0.696 | 0.587 |
| 2025_hungarian_grand_prix | 27 | 0.480 | 0.554 | 0.496 |
| 2025_italian_grand_prix | 11 | 0.350 | 0.626 | 0.623 |
| 2025_japanese_grand_prix | 20 | 0.592 | 0.762 | 0.783 |
| 2025_las_vegas_grand_prix | 10 | 0.562 | 0.591 | 0.626 |
| 2025_mexico_city_grand_prix | 25 | 0.546 | 0.643 | 0.629 |
| 2025_monaco_grand_prix | 19 | 0.983 | 1.359 | 1.359 |
| 2025_qatar_grand_prix | 21 | 0.492 | 0.438 | 0.406 |
| 2025_sao_paulo_grand_prix | 33 | 0.418 | 0.509 | 0.468 |
| 2025_saudi_arabian_grand_prix | 13 | 0.393 | 0.583 | 0.578 |
| 2025_singapore_grand_prix | 19 | 0.644 | 0.620 | 0.597 |
| 2025_spanish_grand_prix | 35 | 0.597 | 0.753 | 0.727 |
| 2025_united_states_grand_prix | 11 | 0.298 | 0.377 | 0.378 |

![Per-race MAE](figures/phase16_per_race_mae.png)

### Error breakdowns

#### Compound transition (ranked groups, n ≥ 20)

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HARD->HARD | 22 | 0.715 | -0.123 | 0.853 | -0.139 | 0.857 | -0.154 |
| MEDIUM->SOFT | 48 | 0.604 | 0.295 | 0.820 | 0.513 | 0.772 | 0.430 |
| MEDIUM->MEDIUM | 30 | 0.517 | -0.132 | 0.632 | -0.014 | 0.604 | -0.130 |
| HARD->MEDIUM | 58 | 0.506 | -0.093 | 0.682 | 0.102 | 0.663 | -0.031 |
| SOFT->MEDIUM | 51 | 0.492 | -0.224 | 0.502 | 0.003 | 0.495 | -0.040 |
| MEDIUM->HARD | 137 | 0.486 | -0.116 | 0.625 | -0.275 | 0.602 | -0.264 |

#### Circuit (ranked groups, n ≥ 20)

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Spanish Grand Prix | 35 | 0.597 | 0.120 | 0.753 | 0.413 | 0.727 | 0.375 |
| Abu Dhabi Grand Prix | 20 | 0.595 | 0.096 | 0.941 | -0.000 | 0.873 | -0.072 |
| Japanese Grand Prix | 20 | 0.592 | -0.279 | 0.762 | -0.273 | 0.783 | -0.397 |
| Mexico City Grand Prix | 25 | 0.546 | 0.184 | 0.643 | 0.371 | 0.629 | 0.350 |
| Chinese Grand Prix | 20 | 0.501 | 0.081 | 0.658 | 0.058 | 0.627 | 0.049 |
| Qatar Grand Prix | 21 | 0.492 | 0.308 | 0.438 | -0.032 | 0.406 | -0.161 |
| Hungarian Grand Prix | 27 | 0.480 | 0.048 | 0.554 | 0.249 | 0.496 | 0.183 |
| Canadian Grand Prix | 21 | 0.435 | -0.299 | 0.699 | -0.436 | 0.649 | -0.349 |
| Austrian Grand Prix | 25 | 0.430 | -0.297 | 0.524 | -0.347 | 0.528 | -0.340 |
| Sao Paulo Grand Prix | 33 | 0.418 | -0.090 | 0.509 | 0.222 | 0.468 | 0.110 |
| Bahrain Grand Prix | 21 | 0.409 | 0.107 | 0.645 | 0.525 | 0.614 | 0.454 |

#### Old tyre age (ranked groups, n ≥ 20)

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| >30 | 73 | 0.640 | -0.091 | 0.811 | 0.170 | 0.783 | 0.052 |
| 11-20 | 123 | 0.504 | -0.061 | 0.674 | -0.102 | 0.638 | -0.094 |
| 21-30 | 167 | 0.489 | -0.069 | 0.599 | -0.015 | 0.588 | -0.077 |

#### Pit-in lap (ranked groups, n ≥ 20)

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| >45 | 47 | 0.626 | -0.039 | 0.777 | 0.116 | 0.764 | 0.013 |
| 31-45 | 109 | 0.561 | -0.016 | 0.695 | 0.154 | 0.657 | 0.052 |
| <=15 | 61 | 0.494 | -0.142 | 0.600 | -0.282 | 0.553 | -0.241 |
| 16-30 | 158 | 0.475 | -0.079 | 0.634 | -0.065 | 0.626 | -0.090 |

#### Pit-window yellow (ranked groups, n ≥ 20)

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no | 371 | 0.524 | -0.065 | 0.663 | -0.014 | 0.640 | -0.060 |

#### Groups with fewer than 20 events

Shown descriptively, not ranked.

| dimension | group | n | Huber MAE (s) | B1 MAE (s) | E2 MAE (s) |
| --- | --- | --- | --- | --- | --- |
| compound_transition | SOFT->HARD | 14 | 0.479 | 0.618 | 0.589 |
| compound_transition | HARD->SOFT | 9 | 0.520 | 0.817 | 0.764 |
| compound_transition | SOFT->SOFT | 6 | 0.509 | 0.868 | 0.801 |
| circuit | Azerbaijan Grand Prix | 12 | 0.591 | 0.657 | 0.681 |
| circuit | Belgian Grand Prix | 1 | 0.417 | 0.272 | 0.216 |
| circuit | Dutch Grand Prix | 2 | 0.526 | 0.311 | 0.308 |
| circuit | Emilia Romagna Grand Prix | 9 | 0.502 | 0.696 | 0.587 |
| circuit | Italian Grand Prix | 11 | 0.350 | 0.626 | 0.623 |
| circuit | Las Vegas Grand Prix | 10 | 0.562 | 0.591 | 0.626 |
| circuit | Monaco Grand Prix | 19 | 0.983 | 1.359 | 1.359 |
| circuit | Saudi Arabian Grand Prix | 13 | 0.393 | 0.583 | 0.578 |
| circuit | Singapore Grand Prix | 19 | 0.644 | 0.620 | 0.597 |
| circuit | United States Grand Prix | 11 | 0.298 | 0.377 | 0.378 |
| old_tyre_age | <=10 | 12 | 0.447 | 0.581 | 0.530 |
| pit_window_yellow | yes | 4 | 0.353 | 0.736 | 0.682 |

### Huber calibration by prediction decile

| decile | n | mean_predicted_s | mean_actual_s |
| --- | --- | --- | --- |
| 1 | 38 | -2.241 | -2.535 |
| 2 | 37 | -1.856 | -1.704 |
| 3 | 38 | -1.695 | -1.746 |
| 4 | 37 | -1.572 | -1.552 |
| 5 | 38 | -1.452 | -1.163 |
| 6 | 37 | -1.344 | -1.386 |
| 7 | 38 | -1.254 | -1.157 |
| 8 | 37 | -1.143 | -1.036 |
| 9 | 38 | -1.036 | -0.973 |
| 10 | 37 | -0.826 | -0.499 |

![Calibration by prediction decile](figures/phase16_calibration.png)

Both calibration axes are target delta in seconds; deciles are ordered by predicted value.

### Ten largest Huber errors

| race | driver | laps | actual (s) | predicted (s) | absolute error (s) | recorded context |
| --- | --- | --- | --- | --- | --- | --- |
| Monaco Grand Prix | HAM | 56-57 | 1.165 | -1.550 | 2.714 | Possible context in recorded features: old tyre age 39 laps; HARD->MEDIUM transition; out-lap +5.1 s vs prior mean. |
| Monaco Grand Prix | ALB | 32-33 | 1.397 | -0.726 | 2.124 | Possible context in recorded features: old tyre age 36 laps; MEDIUM->MEDIUM transition; out-lap +5.3 s vs prior mean. |
| Monaco Grand Prix | STR | 17-18 | -2.915 | -1.018 | 1.897 | Possible context in recorded features: old tyre age 18 laps; HARD->HARD transition. |
| Hungarian Grand Prix | COL | 35-36 | -0.234 | -2.110 | 1.876 | Possible context in recorded features: old tyre age 22 laps; HARD->HARD transition; out-lap +22.1 s vs prior mean. |
| Singapore Grand Prix | HUL | 25-26 | -0.172 | -1.903 | 1.731 | Possible context in recorded features: old tyre age 25 laps; MEDIUM->HARD transition; out-lap +16.1 s vs prior mean. |
| Monaco Grand Prix | STR | 64-65 | -3.788 | -2.156 | 1.632 | Possible context in recorded features: old tyre age 48 laps; HARD->MEDIUM transition; out-lap -0.7 s vs prior mean. |
| Japanese Grand Prix | HUL | 22-23 | 0.484 | -1.086 | 1.570 | Possible context in recorded features: old tyre age 22 laps; MEDIUM->HARD transition; out-lap +20.1 s vs prior mean. |
| Monaco Grand Prix | TSU | 73-74 | -0.258 | -1.799 | 1.541 | Possible context in recorded features: old tyre age 72 laps; HARD->MEDIUM transition; out-lap +3.8 s vs prior mean. |
| Japanese Grand Prix | SAI | 33-34 | -3.731 | -2.259 | 1.472 | Possible context in recorded features: old tyre age 33 laps; MEDIUM->SOFT transition; out-lap +17.8 s vs prior mean. |
| Monaco Grand Prix | NOR | 50-51 | -0.137 | -1.607 | 1.469 | Possible context in recorded features: old tyre age 31 laps; HARD->HARD transition; out-lap +2.7 s vs prior mean. |

Context notes use recorded tyre, compound, pit-window and out-lap features only; they do not infer unrecorded causes.

![Huber ridge residual distribution](figures/phase16_residuals.png)

Huber ridge MAE is 0.522 s per lap. Since the target averages two post-stop laps, this corresponds to approximately 1.04 s of two-lap time-gain error on average.

## Sensitivity, not the official result

Every row below excludes Monaco and is a sensitivity analysis, not the official result. Huber-minus-B1 MAE difference is -0.130 s with 95% race-bootstrap CI [-0.178, -0.086] s.

| rank | model | n | MAE (s) | MAE CI low (s) | MAE CI high (s) | RMSE (s) | Median AE (s) | Bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Huber ridge | 356 | 0.497 | 0.457 | 0.537 | 0.608 | 0.429 | -0.042 |
| 2 | MLP | 356 | 0.498 | 0.453 | 0.548 | 0.619 | 0.427 | -0.095 |
| 3 | BL-RNN | 356 | 0.535 | 0.483 | 0.587 | 0.661 | 0.457 | 0.015 |
| 4 | BL-E2 | 356 | 0.537 | 0.488 | 0.585 | 0.659 | 0.454 | -0.036 |
| 5 | E1 event ridge | 356 | 0.574 | 0.494 | 0.662 | 0.739 | 0.461 | -0.058 |
| 6 | E2 event LSTM | 356 | 0.602 | 0.543 | 0.665 | 0.751 | 0.527 | -0.029 |
| 7 | RNN V4 rollout | 356 | 0.605 | 0.536 | 0.674 | 0.760 | 0.493 | 0.073 |
| 8 | LSTM V4 rollout | 356 | 0.609 | 0.537 | 0.681 | 0.773 | 0.507 | 0.130 |
| 9 | B1 | 356 | 0.627 | 0.568 | 0.692 | 0.779 | 0.533 | 0.019 |

Two-lap time-gain reading: 0.99 s mean Huber error after excluding Monaco.

### Sensitivity per-race MAE

| race_id | n | Huber MAE (s) | B1 MAE (s) | E2 MAE (s) |
| --- | --- | --- | --- | --- |
| 2025_abu_dhabi_grand_prix | 20 | 0.595 | 0.941 | 0.873 |
| 2025_austrian_grand_prix | 25 | 0.430 | 0.524 | 0.528 |
| 2025_azerbaijan_grand_prix | 12 | 0.591 | 0.657 | 0.681 |
| 2025_bahrain_grand_prix | 21 | 0.409 | 0.645 | 0.614 |
| 2025_belgian_grand_prix | 1 | 0.417 | 0.272 | 0.216 |
| 2025_canadian_grand_prix | 21 | 0.435 | 0.699 | 0.649 |
| 2025_chinese_grand_prix | 20 | 0.501 | 0.658 | 0.627 |
| 2025_dutch_grand_prix | 2 | 0.526 | 0.311 | 0.308 |
| 2025_emilia_romagna_grand_prix | 9 | 0.502 | 0.696 | 0.587 |
| 2025_hungarian_grand_prix | 27 | 0.480 | 0.554 | 0.496 |
| 2025_italian_grand_prix | 11 | 0.350 | 0.626 | 0.623 |
| 2025_japanese_grand_prix | 20 | 0.592 | 0.762 | 0.783 |
| 2025_las_vegas_grand_prix | 10 | 0.562 | 0.591 | 0.626 |
| 2025_mexico_city_grand_prix | 25 | 0.546 | 0.643 | 0.629 |
| 2025_qatar_grand_prix | 21 | 0.492 | 0.438 | 0.406 |
| 2025_sao_paulo_grand_prix | 33 | 0.418 | 0.509 | 0.468 |
| 2025_saudi_arabian_grand_prix | 13 | 0.393 | 0.583 | 0.578 |
| 2025_singapore_grand_prix | 19 | 0.644 | 0.620 | 0.597 |
| 2025_spanish_grand_prix | 35 | 0.597 | 0.753 | 0.727 |
| 2025_united_states_grand_prix | 11 | 0.298 | 0.377 | 0.378 |

### Sensitivity error breakdowns

#### Compound transition (ranked groups, n ≥ 20)

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MEDIUM->SOFT | 47 | 0.592 | 0.327 | 0.795 | 0.566 | 0.746 | 0.482 |
| SOFT->MEDIUM | 51 | 0.492 | -0.224 | 0.502 | 0.003 | 0.495 | -0.040 |
| MEDIUM->HARD | 134 | 0.483 | -0.108 | 0.612 | -0.255 | 0.590 | -0.245 |
| HARD->MEDIUM | 51 | 0.438 | -0.032 | 0.582 | 0.153 | 0.552 | 0.016 |
| MEDIUM->MEDIUM | 28 | 0.436 | -0.024 | 0.540 | 0.122 | 0.512 | -0.004 |

#### Circuit (ranked groups, n ≥ 20)

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Spanish Grand Prix | 35 | 0.597 | 0.120 | 0.753 | 0.413 | 0.727 | 0.375 |
| Abu Dhabi Grand Prix | 20 | 0.595 | 0.096 | 0.941 | -0.000 | 0.873 | -0.072 |
| Japanese Grand Prix | 20 | 0.592 | -0.279 | 0.762 | -0.273 | 0.783 | -0.397 |
| Mexico City Grand Prix | 25 | 0.546 | 0.184 | 0.643 | 0.371 | 0.629 | 0.350 |
| Chinese Grand Prix | 20 | 0.501 | 0.081 | 0.658 | 0.058 | 0.627 | 0.049 |
| Qatar Grand Prix | 21 | 0.492 | 0.308 | 0.438 | -0.032 | 0.406 | -0.161 |
| Hungarian Grand Prix | 27 | 0.480 | 0.048 | 0.554 | 0.249 | 0.496 | 0.183 |
| Canadian Grand Prix | 21 | 0.435 | -0.299 | 0.699 | -0.436 | 0.649 | -0.349 |
| Austrian Grand Prix | 25 | 0.430 | -0.297 | 0.524 | -0.347 | 0.528 | -0.340 |
| Sao Paulo Grand Prix | 33 | 0.418 | -0.090 | 0.509 | 0.222 | 0.468 | 0.110 |
| Bahrain Grand Prix | 21 | 0.409 | 0.107 | 0.645 | 0.525 | 0.614 | 0.454 |

#### Old tyre age (ranked groups, n ≥ 20)

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| >30 | 65 | 0.543 | 0.010 | 0.704 | 0.294 | 0.671 | 0.172 |
| 11-20 | 116 | 0.489 | -0.056 | 0.638 | -0.086 | 0.600 | -0.080 |
| 21-30 | 163 | 0.488 | -0.063 | 0.593 | -0.001 | 0.581 | -0.062 |

#### Pit-in lap (ranked groups, n ≥ 20)

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 31-45 | 106 | 0.541 | 0.011 | 0.660 | 0.195 | 0.624 | 0.090 |
| >45 | 40 | 0.506 | 0.103 | 0.662 | 0.268 | 0.634 | 0.165 |
| <=15 | 61 | 0.494 | -0.142 | 0.600 | -0.282 | 0.553 | -0.241 |
| 16-30 | 149 | 0.465 | -0.078 | 0.606 | -0.050 | 0.598 | -0.079 |

#### Pit-window yellow (ranked groups, n ≥ 20)

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no | 352 | 0.499 | -0.041 | 0.626 | 0.019 | 0.601 | -0.029 |

#### Groups with fewer than 20 events

Shown descriptively, not ranked.

| dimension | group | n | Huber MAE (s) | B1 MAE (s) | E2 MAE (s) |
| --- | --- | --- | --- | --- | --- |
| compound_transition | SOFT->HARD | 14 | 0.479 | 0.618 | 0.589 |
| compound_transition | HARD->HARD | 18 | 0.619 | 0.761 | 0.761 |
| compound_transition | HARD->SOFT | 7 | 0.563 | 0.840 | 0.815 |
| compound_transition | SOFT->SOFT | 6 | 0.509 | 0.868 | 0.801 |
| circuit | Azerbaijan Grand Prix | 12 | 0.591 | 0.657 | 0.681 |
| circuit | Belgian Grand Prix | 1 | 0.417 | 0.272 | 0.216 |
| circuit | Dutch Grand Prix | 2 | 0.526 | 0.311 | 0.308 |
| circuit | Emilia Romagna Grand Prix | 9 | 0.502 | 0.696 | 0.587 |
| circuit | Italian Grand Prix | 11 | 0.350 | 0.626 | 0.623 |
| circuit | Las Vegas Grand Prix | 10 | 0.562 | 0.591 | 0.626 |
| circuit | Saudi Arabian Grand Prix | 13 | 0.393 | 0.583 | 0.578 |
| circuit | Singapore Grand Prix | 19 | 0.644 | 0.620 | 0.597 |
| circuit | United States Grand Prix | 11 | 0.298 | 0.377 | 0.378 |
| old_tyre_age | <=10 | 12 | 0.447 | 0.581 | 0.530 |
| pit_window_yellow | yes | 4 | 0.353 | 0.736 | 0.682 |

### Sensitivity calibration and largest errors

| decile | n | mean_predicted_s | mean_actual_s |
| --- | --- | --- | --- |
| 1 | 36 | -2.221 | -2.487 |
| 2 | 36 | -1.852 | -1.744 |
| 3 | 35 | -1.696 | -1.716 |
| 4 | 36 | -1.575 | -1.679 |
| 5 | 35 | -1.454 | -1.206 |
| 6 | 36 | -1.350 | -1.399 |
| 7 | 36 | -1.261 | -1.137 |
| 8 | 35 | -1.156 | -1.040 |
| 9 | 36 | -1.050 | -0.954 |
| 10 | 35 | -0.884 | -0.705 |

| race | driver | laps | actual (s) | predicted (s) | absolute error (s) | recorded context |
| --- | --- | --- | --- | --- | --- | --- |
| Hungarian Grand Prix | COL | 35-36 | -0.234 | -2.110 | 1.876 | Possible context in recorded features: old tyre age 22 laps; HARD->HARD transition; out-lap +22.1 s vs prior mean. |
| Singapore Grand Prix | HUL | 25-26 | -0.172 | -1.903 | 1.731 | Possible context in recorded features: old tyre age 25 laps; MEDIUM->HARD transition; out-lap +16.1 s vs prior mean. |
| Japanese Grand Prix | HUL | 22-23 | 0.484 | -1.086 | 1.570 | Possible context in recorded features: old tyre age 22 laps; MEDIUM->HARD transition; out-lap +20.1 s vs prior mean. |
| Japanese Grand Prix | SAI | 33-34 | -3.731 | -2.259 | 1.472 | Possible context in recorded features: old tyre age 33 laps; MEDIUM->SOFT transition; out-lap +17.8 s vs prior mean. |
| Chinese Grand Prix | HUL | 20-21 | -3.537 | -2.083 | 1.454 | Possible context in recorded features: old tyre age 20 laps; MEDIUM->HARD transition; out-lap +16.3 s vs prior mean. |
| Singapore Grand Prix | ALO | 27-28 | -0.007 | -1.406 | 1.400 | Possible context in recorded features: old tyre age 30 laps; SOFT->MEDIUM transition; out-lap +24.1 s vs prior mean. |
| Las Vegas Grand Prix | HAM | 29-30 | -0.138 | -1.519 | 1.382 | Possible context in recorded features: old tyre age 29 laps; HARD->MEDIUM transition; out-lap +20.1 s vs prior mean. |
| Hungarian Grand Prix | ALO | 39-40 | -0.587 | -1.938 | 1.351 | Possible context in recorded features: old tyre age 40 laps; MEDIUM->HARD transition; out-lap +18.5 s vs prior mean. |
| Azerbaijan Grand Prix | BEA | 28-29 | -2.708 | -1.379 | 1.328 | Possible context in recorded features: old tyre age 28 laps; HARD->MEDIUM transition; out-lap +16.0 s vs prior mean. |
| Chinese Grand Prix | BOR | 26-27 | -3.420 | -2.099 | 1.320 | Possible context in recorded features: old tyre age 25 laps; HARD->HARD transition; out-lap +16.4 s vs prior mean. |

## Reference-pace check

Step 1 passed on 2023/2024: no in-lap, out-lap, lap 1, SC/VSC, or red-flag lap entered the three-lap feature or target reference across 928 eligible events. Mean and maximum absolute recomputation differences were 2.71e-15 s and 1.42e-14 s. See [the full reference-pace report](phase16_reference_pace_check.md).
