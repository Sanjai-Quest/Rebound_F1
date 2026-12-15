# Phase 17: 2025 model X-ray

Source: committed Phase 16 predictions; SHA-256 `71de340225c886d1d44181d9f7045b348bea9218379e0dd9edd011f19780eb7d`.

The committed prediction file supplies event IDs, races, drivers, actual targets and all nine model predictions. For the six fixed-rule examples only, the approved context columns were read from `data/processed/rebound_features_2025.csv` and matched by event ID. No other 2025 file was used.

All target and prediction values below are seconds per lap. Bias is prediction minus actual. Calibration slope is the coefficient from an intercept-including regression of actual on prediction.

## Nine-model statistics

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

![Target and prediction distributions](figures/phase17_prediction_distributions.png)

![Predicted versus actual](figures/phase17_predicted_vs_actual.png)

## Prediction correlations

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

## Pairwise disagreement

Entries are mean absolute prediction differences in seconds per lap.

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

## Six fixed-rule stops

| selection_rule | race | driver | Pit-in/out laps | Pit-in lap | Actual (s/lap) | Huber ridge | B1 | MLP | E1 event ridge | E2 event LSTM | RNN V4 rollout | LSTM V4 rollout | BL-E2 | BL-RNN | Old tyre age (laps) | compound_transition | Out-lap delta (s) | flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Typical stop | Spanish Grand Prix | OCO | 43-44 | 43 | -2.464 | -2.031 | -1.391 | -1.976 | -0.949 | -1.488 | -1.432 | -1.438 | -1.759 | -1.731 | 23.000 | MEDIUM->MEDIUM | 16.266 | pit-window yellow: no |
| Largest Huber error | Monaco Grand Prix | HAM | 56-57 | 56 | 1.165 | -1.550 | -1.391 | -1.713 | -1.882 | -1.436 | -1.520 | -1.482 | -1.493 | -1.535 | 39.000 | HARD->MEDIUM | 5.115 | pit-window yellow: no |
| Largest Huber/RNN disagreement | Monaco Grand Prix | BEA | 17-18 | 17 | -2.998 | -3.021 | -1.391 | -3.268 | -1.362 | -1.424 | -1.025 | -0.905 | -2.223 | -2.023 | 16.000 | HARD->MEDIUM | -0.980 | pit-window yellow: no |
| Most negative actual | Singapore Grand Prix | SAI | 50-51 | 50 | -3.990 | -2.935 | -1.391 | -3.215 | -2.719 | -1.670 | -1.840 | -1.731 | -2.303 | -2.388 | 50.000 | MEDIUM->SOFT | 13.378 | pit-window yellow: no |
| Most positive actual | Monaco Grand Prix | ALB | 32-33 | 32 | 1.397 | -0.726 | -1.391 | -0.976 | -1.357 | -1.258 | -1.364 | -1.337 | -0.992 | -1.045 | 36.000 | MEDIUM->MEDIUM | 5.327 | pit-window yellow: no |
| Largest Huber error at Monaco | Monaco Grand Prix | STR | 17-18 | 17 | -2.915 | -1.018 | -1.391 | -1.265 | -1.168 | -1.214 | -1.011 | -0.914 | -1.116 | -1.014 | 18.000 | HARD->HARD | 0.141 | pit-window yellow: no |

The Monaco BEA stop shows the main result in one case: the actual gain was -3.00 s/lap, Huber ridge predicted -3.02, and RNN V4 and LSTM V4 predicted -1.03 and -0.91.

![Six example stops](figures/phase17_example_stops.png)

![Prediction correlation matrix](figures/phase17_prediction_correlations.png)
