# REBOUND: final results

## 1. The question

Predict, in seconds per lap, how much faster or slower a driver's first two complete racing laps after a tyre replacement are than the three clean laps before pit-in. A negative target means faster after the stop. The prediction is made at the end of the out-lap.

## 2. The answer

**Huber ridge beat B1 on 2025: the 95% CI of the MAE difference is entirely below zero.** Huber ridge MAE was 0.522 s/lap and B1 MAE was 0.664 s/lap, a difference of -0.142 s/lap. The independently recomputed race-bootstrap 95% CI for MAE(Huber) − MAE(B1) is -0.193 to -0.094 s/lap (2,000 resamples, seed 0).

**Huber ridge beat B1 on 2026: the 95% CI of the MAE difference is entirely below zero.** Huber ridge MAE was 0.491 s/lap and B1 MAE was 0.640 s/lap. The race-bootstrap 95% CI for the difference is -0.216 to -0.092 s/lap (2,000 resamples, seed 0).

The Huber MAEs correspond to about 1.04 s (2025) and 0.98 s (2026) across the two-lap target window. These are typical absolute errors on the predicted time gain, not guaranteed race-time losses.

## 3. All nine models

### 2025

| model | n | MAE (s/lap) | RMSE (s/lap) | Bias (s/lap) |
| --- | --- | --- | --- | --- |
| Huber ridge | 375 | 0.522 | 0.654 | -0.066 |
| MLP | 375 | 0.528 | 0.672 | -0.125 |
| BL-RNN | 375 | 0.568 | 0.714 | -0.013 |
| BL-E2 | 375 | 0.569 | 0.711 | -0.063 |
| E1 event ridge | 375 | 0.619 | 0.807 | -0.090 |
| E2 event LSTM | 375 | 0.640 | 0.809 | -0.060 |
| RNN V4 rollout | 375 | 0.644 | 0.819 | 0.039 |
| LSTM V4 rollout | 375 | 0.648 | 0.831 | 0.096 |
| B1 | 375 | 0.664 | 0.834 | -0.014 |

### 2024 Setup B versus 2025 exp2

| model | 2024 Setup B MAE (s/lap) | 2025 MAE (s/lap) | change (s/lap) |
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

### Without Monaco: sensitivity, not the official result

| model | n | MAE (s/lap) | RMSE (s/lap) | Bias (s/lap) |
| --- | --- | --- | --- | --- |
| Huber ridge | 356 | 0.497 | 0.608 | -0.042 |
| MLP | 356 | 0.498 | 0.619 | -0.095 |
| BL-RNN | 356 | 0.535 | 0.661 | 0.015 |
| BL-E2 | 356 | 0.537 | 0.659 | -0.036 |
| E1 event ridge | 356 | 0.574 | 0.739 | -0.058 |
| E2 event LSTM | 356 | 0.602 | 0.751 | -0.029 |
| RNN V4 rollout | 356 | 0.605 | 0.760 | 0.073 |
| LSTM V4 rollout | 356 | 0.609 | 0.773 | 0.130 |
| B1 | 356 | 0.627 | 0.779 | 0.019 |

## 4. 2026 final test

**Huber ridge beat B1 on 2026: the 95% CI of the MAE difference is entirely below zero.** Huber ridge MAE was 0.491 s/lap and B1 MAE was 0.640 s/lap, a difference of -0.149 s/lap. The race-level bootstrap 95% CI for MAE(Huber) − MAE(B1) was -0.216 to -0.092 s/lap (2,000 resamples, seed 0).

### All nine model-v2 models

| model | n | MAE (s/lap) | RMSE (s/lap) | Bias (s/lap) |
| --- | ---: | ---: | ---: | ---: |
| MLP | 254 | 0.489 | 0.734 | 0.023 |
| Huber ridge | 254 | 0.491 | 0.732 | 0.009 |
| BL-RNN | 254 | 0.529 | 0.772 | 0.087 |
| BL-E2 | 254 | 0.532 | 0.782 | 0.070 |
| E1 event ridge | 254 | 0.613 | 0.858 | 0.072 |
| RNN V4 rollout | 254 | 0.630 | 0.904 | 0.164 |
| E2 event LSTM | 254 | 0.635 | 0.913 | 0.131 |
| B1 | 254 | 0.640 | 0.907 | 0.172 |
| LSTM V4 rollout | 254 | 0.641 | 0.912 | 0.191 |

### model-v1.1 versus model-v2 on the same 2026 events

| model | n | model-v1.1 MAE (s/lap) | model-v2 MAE (s/lap) |
| --- | ---: | ---: | ---: |
| Huber ridge | 254 | 0.485 | 0.491 |
| B1 | 254 | 0.639 | 0.640 |
| MLP | 254 | 0.487 | 0.489 |
| E1 event ridge | 254 | 0.636 | 0.613 |
| E2 event LSTM | 254 | 0.634 | 0.635 |
| RNN V4 rollout | 254 | 0.660 | 0.630 |
| LSTM V4 rollout | 254 | 0.686 | 0.641 |
| BL-E2 | 254 | 0.540 | 0.532 |
| BL-RNN | 254 | 0.550 | 0.529 |

The paired race-bootstrap CI for MAE(model-v2 Huber) − MAE(model-v1.1 Huber) was 0.007 s/lap [-0.010, 0.022] (2,000 resamples, seed 0).

### Sensitivity, not the official result

Without Monaco: sensitivity, not the official result. Huber ridge MAE was 0.474 s/lap and B1 MAE was 0.626 s/lap; the difference was -0.153 s/lap with a 95% race-bootstrap CI of -0.223 to -0.094.

Without races flagged for a mandated stint limit or mandatory-stop rule: sensitivity, not the official result. This cut removes Qatar. Huber ridge MAE was 0.495 s/lap and B1 MAE was 0.651 s/lap; the difference was -0.156 s/lap with a 95% race-bootstrap CI of -0.231 to -0.096.

The mean actual target was -1.55 s/lap, compared with the model-v2 B1 training median of -1.38 s/lap.

## 5. Model X-Ray (2025 backtest)

The source is the committed Phase 16 predictions file, SHA-256 `71de340225c886d1d44181d9f7045b348bea9218379e0dd9edd011f19780eb7d`. It contains 375 stops from 21 races. The actual target has SD 0.834 s/lap. Huber's prediction SD is 0.409 s/lap, compared with 0.000 s/lap for B1.

| model | n | MAE (s/lap) | RMSE (s/lap) | Bias (s/lap) | Prediction mean (s/lap) | Prediction SD (s/lap) | Actual SD (s/lap) | Prediction min (s/lap) | Prediction max (s/lap) | Actual min (s/lap) | Actual max (s/lap) | Pearson r | R² | Calibration slope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Huber ridge | 375 | 0.522 | 0.654 | -0.066 | -1.443 | 0.409 | 0.834 | -3.021 | -0.256 | -3.990 | 1.397 | 0.645 | 0.386 | 1.316 |
| B1 | 375 | 0.664 | 0.834 | -0.014 | -1.391 | 0.000 | 0.834 | -1.391 | -1.391 | -3.990 | 1.397 | undefined (constant prediction) | -0.000 | undefined (constant prediction) |
| MLP | 375 | 0.528 | 0.672 | -0.125 | -1.502 | 0.412 | 0.834 | -3.268 | -0.487 | -3.990 | 1.397 | 0.624 | 0.350 | 1.264 |
| E1 event ridge | 375 | 0.619 | 0.807 | -0.090 | -1.467 | 0.362 | 0.834 | -2.719 | -0.007 | -3.990 | 1.397 | 0.303 | 0.063 | 0.699 |
| E2 event LSTM | 375 | 0.640 | 0.809 | -0.060 | -1.437 | 0.103 | 0.834 | -1.689 | -1.145 | -3.990 | 1.397 | 0.326 | 0.060 | 2.651 |
| RNN V4 rollout | 375 | 0.644 | 0.819 | 0.039 | -1.338 | 0.194 | 0.834 | -1.882 | -0.823 | -3.990 | 1.397 | 0.197 | 0.035 | 0.847 |
| LSTM V4 rollout | 375 | 0.648 | 0.831 | 0.096 | -1.281 | 0.229 | 0.834 | -1.847 | -0.671 | -3.990 | 1.397 | 0.176 | 0.008 | 0.642 |
| BL-E2 | 375 | 0.569 | 0.711 | -0.063 | -1.440 | 0.232 | 0.834 | -2.303 | -0.787 | -3.990 | 1.397 | 0.641 | 0.273 | 2.305 |
| BL-RNN | 375 | 0.568 | 0.714 | -0.013 | -1.390 | 0.255 | 0.834 | -2.388 | -0.703 | -3.990 | 1.397 | 0.592 | 0.268 | 1.935 |

![2025 prediction distributions](figures/phase17_prediction_distributions.png)

![Prediction versus actual](figures/phase17_predicted_vs_actual.png)

### Prediction correlation matrix

| model | Huber ridge | B1 | MLP | E1 event ridge | E2 event LSTM | RNN V4 rollout | LSTM V4 rollout | BL-E2 | BL-RNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Huber ridge | 1.000 | undefined (constant prediction) | 0.946 | 0.492 | 0.445 | 0.350 | 0.319 | 0.980 | 0.934 |
| B1 | undefined (constant prediction) | undefined (constant prediction) | undefined (constant prediction) | undefined (constant prediction) | undefined (constant prediction) | undefined (constant prediction) | undefined (constant prediction) | undefined (constant prediction) | undefined (constant prediction) |
| MLP | 0.946 | undefined (constant prediction) | 1.000 | 0.557 | 0.473 | 0.388 | 0.380 | 0.939 | 0.906 |
| E1 event ridge | 0.492 | undefined (constant prediction) | 0.557 | 1.000 | 0.695 | 0.732 | 0.712 | 0.587 | 0.673 |
| E2 event LSTM | 0.445 | undefined (constant prediction) | 0.473 | 0.695 | 1.000 | 0.659 | 0.588 | 0.614 | 0.607 |
| RNN V4 rollout | 0.350 | undefined (constant prediction) | 0.388 | 0.732 | 0.659 | 1.000 | 0.967 | 0.454 | 0.660 |
| LSTM V4 rollout | 0.319 | undefined (constant prediction) | 0.380 | 0.712 | 0.588 | 0.967 | 1.000 | 0.412 | 0.623 |
| BL-E2 | 0.980 | undefined (constant prediction) | 0.939 | 0.587 | 0.614 | 0.454 | 0.412 | 1.000 | 0.958 |
| BL-RNN | 0.934 | undefined (constant prediction) | 0.906 | 0.673 | 0.607 | 0.660 | 0.623 | 0.958 | 1.000 |

### Pairwise prediction disagreement (mean absolute difference, s/lap)

| model | Huber ridge | B1 | MLP | E1 event ridge | E2 event LSTM | RNN V4 rollout | LSTM V4 rollout | BL-E2 | BL-RNN |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Huber ridge | 0.000 | 0.321 | 0.116 | 0.303 | 0.295 | 0.308 | 0.334 | 0.147 | 0.154 |
| B1 | 0.321 | 0.000 | 0.319 | 0.285 | 0.087 | 0.160 | 0.204 | 0.185 | 0.207 |
| MLP | 0.116 | 0.319 | 0.000 | 0.278 | 0.282 | 0.315 | 0.344 | 0.163 | 0.182 |
| E1 event ridge | 0.303 | 0.285 | 0.278 | 0.000 | 0.231 | 0.221 | 0.252 | 0.226 | 0.217 |
| E2 event LSTM | 0.295 | 0.087 | 0.282 | 0.231 | 0.000 | 0.146 | 0.199 | 0.147 | 0.174 |
| RNN V4 rollout | 0.308 | 0.160 | 0.315 | 0.221 | 0.146 | 0.000 | 0.071 | 0.195 | 0.154 |
| LSTM V4 rollout | 0.334 | 0.204 | 0.344 | 0.252 | 0.199 | 0.071 | 0.000 | 0.237 | 0.186 |
| BL-E2 | 0.147 | 0.185 | 0.163 | 0.226 | 0.147 | 0.195 | 0.237 | 0.000 | 0.073 |
| BL-RNN | 0.154 | 0.207 | 0.182 | 0.217 | 0.174 | 0.154 | 0.186 | 0.073 | 0.000 |

### Six example stops selected by fixed rules

| selection_rule | race | driver | Pit-in/out laps | Pit-in lap | actual_s | Huber ridge | B1 | MLP | E1 event ridge | E2 event LSTM | RNN V4 rollout | LSTM V4 rollout | BL-E2 | BL-RNN | old_tyre_age_laps | compound_transition | out_lap_delta_s | flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Typical stop | Spanish Grand Prix | OCO | 43-44 | 43 | -2.464 | -2.031 | -1.391 | -1.976 | -0.949 | -1.488 | -1.432 | -1.438 | -1.759 | -1.731 | 23.000 | MEDIUM->MEDIUM | 16.266 | pit-window yellow: no |
| Largest Huber error | Monaco Grand Prix | HAM | 56-57 | 56 | 1.165 | -1.550 | -1.391 | -1.713 | -1.882 | -1.436 | -1.520 | -1.482 | -1.493 | -1.535 | 39.000 | HARD->MEDIUM | 5.115 | pit-window yellow: no |
| Largest Huber/RNN disagreement | Monaco Grand Prix | BEA | 17-18 | 17 | -2.998 | -3.021 | -1.391 | -3.268 | -1.362 | -1.424 | -1.025 | -0.905 | -2.223 | -2.023 | 16.000 | HARD->MEDIUM | -0.980 | pit-window yellow: no |
| Most negative actual | Singapore Grand Prix | SAI | 50-51 | 50 | -3.990 | -2.935 | -1.391 | -3.215 | -2.719 | -1.670 | -1.840 | -1.731 | -2.303 | -2.388 | 50.000 | MEDIUM->SOFT | 13.378 | pit-window yellow: no |
| Most positive actual | Monaco Grand Prix | ALB | 32-33 | 32 | 1.397 | -0.726 | -1.391 | -0.976 | -1.357 | -1.258 | -1.364 | -1.337 | -0.992 | -1.045 | 36.000 | MEDIUM->MEDIUM | 5.327 | pit-window yellow: no |
| Largest Huber error at Monaco | Monaco Grand Prix | STR | 17-18 | 17 | -2.915 | -1.018 | -1.391 | -1.265 | -1.168 | -1.214 | -1.011 | -0.914 | -1.116 | -1.014 | 18.000 | HARD->HARD | 0.141 | pit-window yellow: no |

The Monaco BEA stop shows the main result in one case: the actual gain was -3.00 s/lap, Huber ridge predicted -3.02, and RNN V4 and LSTM V4 predicted -1.03 and -0.91.

![Six example stops](figures/phase17_example_stops.png)

![Prediction correlation heatmap](figures/phase17_prediction_correlations.png)

Method note: Tyre age, compounds, out-lap delta, pit-in lap and pit-window-yellow context for the six examples were read only from `data/processed/rebound_features_2025.csv`, matched by event_id after verifying the committed predictions SHA-256. No other 2025 file was opened.

## 6. Why the sequence models fell short

### Shrinkage to the mean

Supported for all three sequence models. Their predictions barely move: SD 0.103 s/lap (E2), 0.194 (RNN V4) and 0.229 (LSTM V4), against 0.834 for the actual target and 0.409 for Huber ridge, and their means sit near B1's -1.391 s/lap. What little they vary tracks the actual values weakly (Pearson r 0.33, 0.20 and 0.18, against 0.65 for Huber). E2's calibration slope of 2.65 is a symptom of this, not a counterexample: when predictions hardly vary, the slope is inflated. RNN V4 and LSTM V4 slopes below 1 mean their small variation is mostly noise. Huber ridge shrinks as well (slope 1.32: real gains spread about 1.3 times wider than its predictions), but far less, and its variation follows reality about three times better.

### Early stopping stops too early

Per-seed best epochs are listed from frozen model-v1.1 configs. No saved training-history files were present, so validation curves were not plotted and no model was retrained for them.

**Verdict:** The configs show short best epochs, but without saved curves the cause remains unclear.

### The signal is in one feature that the linear model gets directly

Phase 15 group permutation increased Huber MAE by 0.138 s for Old stint; all other groups were below 0.02 s. E2 event LSTM does not include previous_mean_pace directly, RNN V4 rollout does not include previous_mean_pace directly, LSTM V4 rollout does not include previous_mean_pace directly; their inputs are the lap sequence.

**Verdict:** The feature-group evidence supports old-stint information as a useful signal, but does not isolate a single feature as the cause.

### Not enough data

Mostly contradicted. From 75% to 100% of the 2023 training races, Huber ridge (0.527 → 0.518 s/lap) and MLP (0.535 → 0.519) kept improving, while E2 (0.618 → 0.624) and RNN V4 (0.615 → 0.619) stayed flat at about 0.62. Within the range tested, extra data helped the feature-based models, not the sequence models, so data size alone doesn't explain the gap. RNN V4 was unstable on the smallest subset (1.267 s/lap at 25%).

### Rollout adds error

Step-1 and step-2 2024 errors below use saved Setup B models and per-seed rollout predictions. Mean step-1 MAE is 0.715 s/lap; mean step-2 MAE is 0.856 s/lap.

**Verdict:** The evidence supports added error at step 2.

### Frozen-config best epochs

| model | early stopping | best epochs by seed | stopping races |
| --- | --- | --- | --- |
| Huber ridge | False | not applicable | none |
| B1 | False | not applicable | none |
| MLP | True | 0:28, 1:35, 2:29, 3:21, 4:32 | 2024_united_states_grand_prix, 2024_mexico_city_grand_prix, 2024_las_vegas_grand_prix, 2024_qatar_grand_prix, 2024_abu_dhabi_grand_prix |
| E1 event ridge | False | not applicable | none |
| E2 event LSTM | True | 0:7, 1:8, 2:4, 3:8, 4:3 | 2024_united_states_grand_prix, 2024_mexico_city_grand_prix, 2024_las_vegas_grand_prix, 2024_qatar_grand_prix, 2024_abu_dhabi_grand_prix |
| RNN V4 rollout | True | 0:10, 1:8, 2:5, 3:3, 4:2 | 2024_united_states_grand_prix, 2024_mexico_city_grand_prix, 2024_las_vegas_grand_prix, 2024_qatar_grand_prix, 2024_abu_dhabi_grand_prix |
| LSTM V4 rollout | True | 0:5, 1:3, 2:3, 3:7, 4:3 | 2024_united_states_grand_prix, 2024_mexico_city_grand_prix, 2024_las_vegas_grand_prix, 2024_qatar_grand_prix, 2024_abu_dhabi_grand_prix |
| BL-E2 | False | not applicable | none |
| BL-RNN | False | not applicable | none |

No saved per-epoch training histories were found under `models/exp2`; validation curves are therefore unavailable. No model was retrained to obtain them.

### Training sizes

| model | training races by season | event rows 2023 | event rows 2024 | sequence rows 2023 | sequence rows 2024 | fit note |
| --- | --- | --- | --- | --- | --- | --- |
| Huber ridge | {"2023": 21, "2024": 22} | 349 | 441 | 0 | 0 | event-level rows |
| B1 | {"2023": 21, "2024": 22} | 349 | 441 | 0 | 0 | event-level rows |
| MLP | {"2023": 21, "2024": 17} | 349 | 362 | 0 | 0 | event-level rows; five 2024 stopping races excluded from fit |
| E1 event ridge | {"2023": 21, "2024": 22} | 349 | 441 | 0 | 0 | event-level rows |
| E2 event LSTM | {"2023": 21, "2024": 17} | 349 | 362 | 0 | 0 | event-level rows; five 2024 stopping races excluded from fit |
| RNN V4 rollout | {"2023": 22, "2024": 18} | 0 | 0 | 13818 | 13114 | lap-sequence rows; five 2024 stopping races excluded from fit |
| LSTM V4 rollout | {"2023": 22, "2024": 18} | 0 | 0 | 13818 | 13114 | lap-sequence rows; five 2024 stopping races excluded from fit |
| BL-E2 | {"2023": 21, "2024": 22} | 349 + 349 | 441 + 362 | 0 | 0 | Huber + E2 component event rows |
| BL-RNN | {"2023": 21, "2024": 22} | 349 | 441 | 13818 | 13114 | component row counts; blend itself has no fit |

### Step-1 and step-2 rollout errors on 2024

| model | n_events | step_1_mae_s | step_2_mae_s | step_1_bias_s | step_2_bias_s |
| --- | --- | --- | --- | --- | --- |
| RNN V4 rollout | 441 | 0.700 | 0.792 | 0.240 | 0.503 |
| LSTM V4 rollout | 441 | 0.730 | 0.919 | 0.349 | 0.720 |

### Development learning curve: 2023 races to 2024

Fractions are nested subsets of complete 2023 races, sampled with seed 0; early stopping uses the last five 2024 races. With 22 races, the requested fractions were rounded up to 6, 11, 17 and 22 whole races (27%, 50%, 77% and 100%). LSTM V4 was excluded from this curve because of run time.

The estimated run time was 2.8 minutes; the successful run took 43.3 seconds.

| 2023 race fraction | training races | model | 2024 events | training event rows | training sequence rows | MAE (s/lap) | seed MAE SD (s/lap) | best epochs by seed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.250 | 6 | Huber ridge | 441 | 102 | 0 | 0.562 | 0.000 |  |
| 0.250 | 6 | MLP | 441 | 102 | 0 | 0.588 | 0.020 | 15,7,30 |
| 0.250 | 6 | E2 event LSTM | 441 | 102 | 0 | 0.647 | 0.006 | 1,1,1 |
| 0.250 | 6 | RNN V4 rollout | 441 | 0 | 3132 | 1.267 | 0.069 | 1,3,3 |
| 0.500 | 11 | Huber ridge | 441 | 182 | 0 | 0.570 | 0.000 |  |
| 0.500 | 11 | MLP | 441 | 182 | 0 | 0.574 | 0.013 | 11,5,22 |
| 0.500 | 11 | E2 event LSTM | 441 | 182 | 0 | 0.624 | 0.006 | 1,1,1 |
| 0.500 | 11 | RNN V4 rollout | 441 | 0 | 6231 | 0.654 | 0.102 | 33,4,31 |
| 0.750 | 17 | Huber ridge | 441 | 261 | 0 | 0.527 | 0.000 |  |
| 0.750 | 17 | MLP | 441 | 261 | 0 | 0.535 | 0.001 | 25,22,23 |
| 0.750 | 17 | E2 event LSTM | 441 | 261 | 0 | 0.618 | 0.007 | 5,33,1 |
| 0.750 | 17 | RNN V4 rollout | 441 | 0 | 9859 | 0.615 | 0.002 | 15,24,24 |
| 1.000 | 22 | Huber ridge | 441 | 349 | 0 | 0.518 | 0.000 |  |
| 1.000 | 22 | MLP | 441 | 349 | 0 | 0.519 | 0.006 | 27,24,22 |
| 1.000 | 22 | E2 event LSTM | 441 | 349 | 0 | 0.624 | 0.005 | 11,9,1 |
| 1.000 | 22 | RNN V4 rollout | 441 | 0 | 13818 | 0.619 | 0.003 | 22,23,30 |

![2023-to-2024 learning curve](figures/phase17_learning_curve.png)

## 7. How the result was protected

- [`model-v1`](https://github.com/Sanjai-Quest/Rebound_F1/tree/model-v1) remains the historical freeze at [69beef4](https://github.com/Sanjai-Quest/Rebound_F1/commit/69beef47fbbaa53885da902969b3f0e586a78fe0). [`model-v1.1`](https://github.com/Sanjai-Quest/Rebound_F1/tree/model-v1.1) was reissued after the preprocessing-fit correction and is the frozen set used for backtesting.
- The scoring method was committed at [b1f34cc](https://github.com/Sanjai-Quest/Rebound_F1/commit/b1f34cc32d21ee676a649a8a102c5592502203d7) before predictions; [`prereg-2025`](https://github.com/Sanjai-Quest/Rebound_F1/tree/prereg-2025) marks the protocol at [a1be957](https://github.com/Sanjai-Quest/Rebound_F1/commit/a1be9578c885e50e358dbcb91320408fce7acccb).
- The scorer correction restoring per-seed recurrent rollouts is [e101575](https://github.com/Sanjai-Quest/Rebound_F1/commit/e101575c5cad950965271420a00e918170a93fe6). It superseded D-014 with D-015; both recurrent ensembles are scored per seed and then averaged.
- The project owner ran the one-shot 2025 scoring. Predictions and their SHA-256 were committed at [5835f74](https://github.com/Sanjai-Quest/Rebound_F1/commit/5835f740da793b68b9b0c61e729252ddfb2e09ad) before metrics; Phase 17 uses that verified CSV for 2025 outcomes and reads only approved context fields for the six examples.
- The backtest results were committed at [aa9e833](https://github.com/Sanjai-Quest/Rebound_F1/commit/aa9e83343ceed792d74fc2c08432a5019da4b6c9) and tagged [`backtest-2025`](https://github.com/Sanjai-Quest/Rebound_F1/tree/backtest-2025).
- The 2026 protocol was pushed under `prereg-2026` before download. The project owner ran the pipeline, one-shot scoring, and metrics; the predictions and SHA-256 were committed before metrics.
- The 2026 result was tagged `final-2026`. `final-2026.1` records the later test and audit bookkeeping correction; the predictions, metrics, and verdict did not change.

## 8. Known limitations

- The event filter covers dry, eligible stops. Australia and Britain were excluded as wet races. Miami was excluded because of ambiguous stint boundaries and incorrect stint progression in the 2025 timing data.
- Monaco is unusual: 2024 pace was managed, and a mandatory two-stop rule applied in 2025 and 2026. The official metrics keep Monaco; both without-Monaco cuts are reported separately as sensitivities.
- Training sizes were 790 events for model-v1.1 (2023–2024) and 1,165 events for model-v2 (2023–2025). The lap-level sequence models have many more training windows, but only a small fraction are rebound windows.
- Restart laps occur in some old-stint clean-lap lists (176 memberships across 2023/2024); this was documented as a limitation, not changed after scoring.
- The 2026 Bahrain Grand Prix was held at Sepang International Circuit, Malaysia (D-026). The pipeline used circuit information from `session_info.json`; no feature change was needed.
- Las Vegas 2026 had no eligible stops because of safety cars.

## 9. What I would try next

- Study the 2026 level shift: stops gained about 0.17 s/lap more than the training median, and the baseline missed it while Huber ridge's bias stayed near zero. Identify which features absorbed it, as analysis only, since no unseen season remains.
- Test a feature-level model that preserves the direct old-stint pace summary, since the 2024 Old-stint permutation increased Huber MAE by 0.138 s and the sequence inputs only receive the lap sequence.
- Improve event eligibility and stint-boundary quality for Miami, based on the recorded 2025 timing limitation; make that change on development data before any new test season.
- Examine two-step rollout training or loss targets if the 2024 step-2 errors exceed step 1; the saved Setup B diagnostics quantify that difference.
