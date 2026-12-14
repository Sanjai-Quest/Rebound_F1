# Phase 15: Model-v1 Freeze and 2024 Error Analysis

## D-008 and the frozen set

The student overrides the Phase 14 headline rule before any 2025 data is touched: Huber ridge is the headline, not BL-RNN. BL-RNN was selected on about 80 stops in the last five 2023 races at w=0.5, the edge of the weight grid; on the 441-stop 2024 validation set it is worse than Huber ridge by +0.045 s [+0.017, +0.075]. Both blends remain comparisons.

The prompt's stated count of 10 conflicts with its role table, which lists 9. Per the student's clarification, this freeze contains exactly those 9 models.

| role | model | key hyperparameters |
| --- | --- | --- |
| headline | Huber ridge | {"alpha": 100.0, "delta": 0.5} |
| reference | B1 | {"statistic": "2023 common-set target median"} |
| comparison | MLP | {"batch_size": 32, "delta": 0.5, "hidden_units": 16, "learning_rate": 0.001, "max_epochs": 300, "patience": 20, "weight_decay": 0.01} |
| comparison | E1 event ridge | {"alpha": 100.0} |
| comparison | E2 event LSTM | {"hidden_units": 8, "loss_type": "huber", "max_epochs": 100, "patience": 10, "weight_decay": 0.001} |
| comparison | RNN V4 rollout | {"hidden_units": 16, "loss_type": "mse", "rebound_weight": 10.0, "reference": "mean3", "weight_decay": 0.01} |
| comparison | LSTM V4 rollout | {"hidden_units": 16, "loss_type": "mse", "rebound_weight": 10.0, "reference": "mean3", "weight_decay": 0.001} |
| comparison | BL-E2 | {"ridge_component": "HuberRidge", "selected_sequence_weight": 0.5, "sequence_component": "E2_event_lstm"} |
| comparison | BL-RNN | {"ridge_component": "HuberRidge", "selected_sequence_weight": 0.5, "sequence_component": "RNN_V4_rollout"} |

Every neural model uses the Setup B hyperparameters and seeds; Huber ridge and E1 retain their Setup B alpha values without retuning. Imputation/scaling statistics are fit on 2023 only, then applied to 2023/2024; neural weights use 2023 plus 2024 excluding the last-five-race validation set. The complete manifest is in [frozen_model.json](../configs/frozen_model.json).

## 2024 Setup B prediction alignment

The source is the 2024 common set (n=441); no model was retrained for this analysis. Reloaded Setup B predictions matched the saved predictions with maximum absolute differences of 6.661e-16 or less for Huber ridge, B1 and E2.

## Huber ridge permutation importance

| feature_group | n_events | repeats | mean_mae_increase_s | std_mae_increase_s |
| --- | --- | --- | --- | --- |
| Tyre | 441 | 30 | 0.019 | 0.005 |
| Old stint | 441 | 30 | 0.138 | 0.013 |
| Pit and out-lap | 441 | 30 | 0.005 | 0.004 |
| Race context | 441 | 30 | 0.013 | 0.002 |
| Weather | 441 | 30 | 0.003 | 0.005 |

The largest average MAE increase is from permuting Old stint (0.138 s); the smallest is Weather (0.003 s). The spread is the standard deviation across 30 fixed-seed, group-wise shuffles.
All columns within a feature group were shuffled together across the 2024 events.

![Permutation importance by feature group](figures/phase15_permutation.png)

The bars show the mean increase in MAE and the error bars show repeat-to-repeat spread, using n=441 events; larger increases indicate more reliance on that feature group. Old-stint information has the clearest impact, while permuting pit/out-lap and weather fields changes MAE little on average.

## 2024 error breakdown

### Compound transition (groups with n >= 15)

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| MEDIUM->HARD | 209 | 0.529 | -0.046 | 0.587 | -0.003 | 0.575 | -0.038 |
| HARD->HARD | 79 | 0.512 | -0.019 | 0.661 | 0.318 | 0.638 | 0.228 |
| HARD->MEDIUM | 59 | 0.542 | 0.253 | 0.784 | 0.609 | 0.764 | 0.586 |
| SOFT->MEDIUM | 29 | 0.402 | 0.180 | 0.547 | 0.317 | 0.536 | 0.343 |
| MEDIUM->SOFT | 18 | 0.501 | 0.312 | 0.580 | 0.528 | 0.586 | 0.494 |
| HARD->SOFT | 16 | 0.404 | 0.034 | 0.824 | 0.824 | 0.721 | 0.716 |
| MEDIUM->MEDIUM | 16 | 0.480 | 0.174 | 0.617 | 0.292 | 0.616 | 0.322 |

Huber ridge's largest group MAE here is HARD->MEDIUM (0.542 s, n=59); its smallest reported group MAE is SOFT->MEDIUM (0.402 s). Bias is mean prediction minus actual, so positive values indicate predictions that are higher than observed target deltas.

### Circuit (sorted by Huber ridge MAE)

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Monaco Grand Prix | 6 | 1.651 | 1.608 | 2.133 | 2.133 | 2.082 | 2.082 |
| Qatar Grand Prix | 2 | 1.143 | -1.143 | 1.413 | -1.413 | 1.505 | -1.505 |
| Las Vegas Grand Prix | 32 | 0.705 | -0.490 | 0.880 | 0.171 | 0.883 | 0.070 |
| Japanese Grand Prix | 27 | 0.692 | 0.358 | 0.902 | 0.788 | 0.867 | 0.732 |
| Singapore Grand Prix | 20 | 0.643 | 0.194 | 0.888 | 0.489 | 0.847 | 0.436 |
| British Grand Prix | 1 | 0.627 | 0.627 | 1.631 | 1.631 | 1.600 | 1.600 |
| Hungarian Grand Prix | 34 | 0.592 | 0.205 | 0.761 | 0.346 | 0.730 | 0.332 |
| Spanish Grand Prix | 40 | 0.556 | 0.298 | 0.581 | 0.456 | 0.581 | 0.452 |
| Azerbaijan Grand Prix | 15 | 0.554 | -0.490 | 0.485 | -0.402 | 0.493 | -0.395 |
| Abu Dhabi Grand Prix | 12 | 0.554 | -0.287 | 0.513 | -0.316 | 0.517 | -0.390 |
| Chinese Grand Prix | 18 | 0.454 | 0.335 | 0.675 | 0.645 | 0.643 | 0.615 |
| Australian Grand Prix | 25 | 0.448 | -0.408 | 0.593 | -0.388 | 0.601 | -0.430 |
| Bahrain Grand Prix | 27 | 0.442 | 0.118 | 0.761 | 0.605 | 0.653 | 0.465 |
| Italian Grand Prix | 24 | 0.428 | 0.009 | 0.518 | -0.178 | 0.514 | -0.170 |
| Dutch Grand Prix | 26 | 0.420 | 0.182 | 0.458 | 0.355 | 0.429 | 0.274 |
| Austrian Grand Prix | 40 | 0.417 | -0.029 | 0.503 | 0.034 | 0.499 | 0.031 |
| Saudi Arabian Grand Prix | 5 | 0.416 | 0.410 | 0.455 | 0.241 | 0.484 | 0.180 |
| Mexico City Grand Prix | 17 | 0.414 | 0.005 | 0.506 | 0.203 | 0.492 | 0.141 |
| United States Grand Prix | 16 | 0.408 | -0.242 | 0.414 | -0.213 | 0.424 | -0.232 |
| Emilia Romagna Grand Prix | 21 | 0.400 | 0.101 | 0.405 | 0.090 | 0.398 | 0.075 |
| Belgian Grand Prix | 25 | 0.338 | 0.085 | 0.391 | 0.219 | 0.373 | 0.203 |
| Miami Grand Prix | 8 | 0.332 | -0.205 | 0.487 | -0.342 | 0.487 | -0.316 |

Huber ridge's largest group MAE here is Monaco Grand Prix (1.651 s, n=6); its smallest reported group MAE is Miami Grand Prix (0.332 s). Bias is mean prediction minus actual, so positive values indicate predictions that are higher than observed target deltas.

![Error by circuit](figures/phase15_error_by_circuit.png)

The grouped bars compare MAE in seconds for Huber ridge, B1 and E2; circuit tick labels include each event count, and the chart covers the same n=441 common-set events. Monaco has the highest Huber error, but its six events make that circuit estimate relatively uncertain.

### Old tyre age

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <=10 | 54 | 0.586 | -0.181 | 0.706 | -0.146 | 0.695 | -0.156 |
| 11-20 | 171 | 0.542 | -0.043 | 0.643 | 0.161 | 0.623 | 0.132 |
| 21-30 | 164 | 0.474 | 0.112 | 0.592 | 0.301 | 0.578 | 0.247 |
| >30 | 52 | 0.510 | 0.316 | 0.705 | 0.570 | 0.678 | 0.515 |

Huber ridge's largest group MAE here is <=10 (0.586 s, n=54); its smallest reported group MAE is 21-30 (0.474 s). Bias is mean prediction minus actual, so positive values indicate predictions that are higher than observed target deltas.

### Pit-in lap

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <=15 | 121 | 0.570 | -0.093 | 0.637 | -0.065 | 0.631 | -0.064 |
| 16-30 | 149 | 0.517 | 0.065 | 0.633 | 0.237 | 0.620 | 0.197 |
| 31-45 | 136 | 0.445 | 0.060 | 0.616 | 0.358 | 0.586 | 0.287 |
| >45 | 35 | 0.633 | 0.312 | 0.760 | 0.644 | 0.732 | 0.592 |

Huber ridge's largest group MAE here is >45 (0.633 s, n=35); its smallest reported group MAE is 31-45 (0.445 s). Bias is mean prediction minus actual, so positive values indicate predictions that are higher than observed target deltas.

### Pit-window yellow

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no | 429 | 0.514 | 0.032 | 0.639 | 0.220 | 0.622 | 0.181 |
| yes | 12 | 0.688 | 0.312 | 0.643 | 0.364 | 0.615 | 0.310 |

Huber ridge's largest group MAE here is yes (0.688 s, n=12); its smallest reported group MAE is no (0.514 s). Bias is mean prediction minus actual, so positive values indicate predictions that are higher than observed target deltas.

## Huber ridge calibration

| decile | n | mean_predicted_s | mean_actual_s |
| --- | --- | --- | --- |
| 1 | 45 | -2.428 | -2.619 |
| 2 | 44 | -1.881 | -1.705 |
| 3 | 44 | -1.686 | -1.605 |
| 4 | 44 | -1.571 | -1.629 |
| 5 | 44 | -1.461 | -1.564 |
| 6 | 44 | -1.361 | -1.382 |
| 7 | 44 | -1.248 | -1.416 |
| 8 | 44 | -1.164 | -1.220 |
| 9 | 44 | -1.069 | -1.075 |
| 10 | 44 | -0.873 | -0.923 |

The deciles are ordered by predicted target delta and contain 44 or 45 events each; means close to the identity line indicate calibration at that prediction level, while departures show systematic over- or under-prediction. The lowest prediction decile's actual mean is more negative than its predicted mean, whereas several middle deciles are close to their predicted values.

![Calibration by prediction decile](figures/phase15_calibration.png)

Both axes are target delta in seconds, and point labels show decile n. The plot uses all n=441 2024 events; it is descriptive, not a new model-selection step.

![Residual versus prediction](figures/phase15_residuals.png)

Residual is actual minus predicted in seconds, so points above zero are underpredictions and points below zero are overpredictions. This is the same n=441 event set and uses Huber ridge's saved Setup B predictions.

## Ten largest Huber ridge errors

| race | driver | laps | actual (s) | predicted (s) | absolute error (s) | data-based cause guess |
| --- | --- | --- | --- | --- | --- | --- |
| Monaco Grand Prix | BOT | 15-16 | -4.799 | -0.506 | 4.293 | Possible context in recorded features: old tyre age 14 laps; MEDIUM->HARD transition; out-lap -1.4 s vs prior mean. |
| Monaco Grand Prix | SAR | 57-58 | -5.781 | -2.388 | 3.394 | Possible context in recorded features: old tyre age 57 laps; HARD->MEDIUM transition; out-lap -1.6 s vs prior mean. |
| Las Vegas Grand Prix | SAI | 10-11 | 0.498 | -1.919 | 2.417 | Possible context in recorded features: old tyre age 10 laps; MEDIUM->HARD transition; out-lap +14.9 s vs prior mean. |
| Italian Grand Prix | PER | 35-36 | 1.131 | -1.052 | 2.183 | Possible context in recorded features: old tyre age 12 laps; HARD->MEDIUM transition; out-lap +20.4 s vs prior mean. |
| Hungarian Grand Prix | OCO | 30-31 | 0.159 | -1.788 | 1.948 | Possible context in recorded features: old tyre age 24 laps; HARD->HARD transition; out-lap +15.9 s vs prior mean. |
| Bahrain Grand Prix | SAR | 10-11 | 0.271 | -1.613 | 1.884 | Possible context in recorded features: old tyre age 10 laps; SOFT->HARD transition; pit window flagged yellow; out-lap +33.0 s vs prior mean. |
| Japanese Grand Prix | HAM | 23-24 | -3.588 | -1.714 | 1.874 | Possible context in recorded features: old tyre age 22 laps; HARD->HARD transition; out-lap +16.1 s vs prior mean. |
| Monaco Grand Prix | VER | 52-53 | -2.893 | -1.135 | 1.758 | Possible context in recorded features: old tyre age 51 laps; MEDIUM->HARD transition; pit window flagged yellow. |
| Japanese Grand Prix | OCO | 19-20 | -3.040 | -1.292 | 1.748 | Possible context in recorded features: old tyre age 18 laps; HARD->HARD transition; out-lap +17.6 s vs prior mean. |
| Las Vegas Grand Prix | LEC | 9-10 | -0.776 | -2.464 | 1.687 | Possible context in recorded features: old tyre age 9 laps; MEDIUM->HARD transition; out-lap +14.1 s vs prior mean. |

These are the ten largest absolute errors in the 2024 common set. The notes state only recorded tyre, compound, pit-window and out-lap context; they do not assert unobserved causes such as safety cars or red flags.

## Race-time interpretation

The headline MAE is 0.518 seconds per lap; because the target averages the two post-stop laps, that means the predicted two-lap time gain misses by about 1.04 seconds on average (2 x MAE).

## Exp2 training times

| model | training_time_seconds | fit_mode | seed_count |
| --- | --- | --- | --- |
| Huber ridge | 0.033 | fixed-alpha Huber ridge | 0 |
| B1 | 0.000 | combined-target median | 0 |
| MLP | 1.166 | early stopping on 2024 last 5 races | 5 |
| E1 event ridge | 0.014 | fixed-alpha LapRidge | 0 |
| E2 event LSTM | 1.931 | early stopping on 2024 last 5 races | 5 |
| RNN V4 rollout | 20.743 | early stopping on 2024 last 5 races | 5 |
| LSTM V4 rollout | 152.376 | early stopping on 2024 last 5 races | 5 |
| BL-E2 | 0.000 | frozen-weight component blend | 0 |
| BL-RNN | 0.000 | frozen-weight component blend | 0 |

Times cover model fitting or baseline/blend construction for each frozen entry; seed_count records the number of neural members fitted. All exp2 weights were built from 2023 and 2024 inputs only. All fitted preprocessing statistics come from 2023 alone.
