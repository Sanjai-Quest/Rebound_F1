# Phase 15.1: Corrected Model-v1.1 Freeze and 2024 Error Analysis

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

Every neural model uses the Setup B hyperparameters and seeds; Huber ridge and E1 retain their Setup B alpha values without retuning. Imputation/scaling statistics are fit on the exact fit rows for each model, excluding the last-five-race validation set for early-stopped models. The complete manifest is in [frozen_model.json](../configs/frozen_model.json).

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

## Highest-MAE groups (n >= 20)

### Compound transition

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| HARD->MEDIUM | 59 | 0.542 | 0.253 | 0.784 | 0.609 | 0.764 | 0.586 |
| MEDIUM->HARD | 209 | 0.529 | -0.046 | 0.587 | -0.003 | 0.575 | -0.038 |
| HARD->HARD | 79 | 0.512 | -0.019 | 0.661 | 0.318 | 0.638 | 0.228 |
| SOFT->MEDIUM | 29 | 0.402 | 0.180 | 0.547 | 0.317 | 0.536 | 0.343 |

Huber ridge's largest group MAE here is HARD->MEDIUM (0.542 s, n=59); its smallest reported group MAE is SOFT->MEDIUM (0.402 s). Bias is mean prediction minus actual, so positive values indicate predictions that are higher than observed target deltas.

### Circuit

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Las Vegas Grand Prix | 32 | 0.705 | -0.490 | 0.880 | 0.171 | 0.883 | 0.070 |
| Japanese Grand Prix | 27 | 0.692 | 0.358 | 0.902 | 0.788 | 0.867 | 0.732 |
| Singapore Grand Prix | 20 | 0.643 | 0.194 | 0.888 | 0.489 | 0.847 | 0.436 |
| Hungarian Grand Prix | 34 | 0.592 | 0.205 | 0.761 | 0.346 | 0.730 | 0.332 |
| Spanish Grand Prix | 40 | 0.556 | 0.298 | 0.581 | 0.456 | 0.581 | 0.452 |
| Australian Grand Prix | 25 | 0.448 | -0.408 | 0.593 | -0.388 | 0.601 | -0.430 |
| Bahrain Grand Prix | 27 | 0.442 | 0.118 | 0.761 | 0.605 | 0.653 | 0.465 |
| Italian Grand Prix | 24 | 0.428 | 0.009 | 0.518 | -0.178 | 0.514 | -0.170 |
| Dutch Grand Prix | 26 | 0.420 | 0.182 | 0.458 | 0.355 | 0.429 | 0.274 |
| Austrian Grand Prix | 40 | 0.417 | -0.029 | 0.503 | 0.034 | 0.499 | 0.031 |
| Emilia Romagna Grand Prix | 21 | 0.400 | 0.101 | 0.405 | 0.090 | 0.398 | 0.075 |
| Belgian Grand Prix | 25 | 0.338 | 0.085 | 0.391 | 0.219 | 0.373 | 0.203 |

Huber ridge's largest group MAE here is Las Vegas Grand Prix (0.705 s, n=32); its smallest reported group MAE is Belgian Grand Prix (0.338 s). Bias is mean prediction minus actual, so positive values indicate predictions that are higher than observed target deltas.

![Error by circuit](figures/phase15_error_by_circuit.png)

The grouped bars compare MAE in seconds for Huber ridge, B1 and E2; only circuits with n >= 20 are ranked, and tick labels show each circuit's event count. The common set contains n=441 events overall.

### Old tyre age

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| <=10 | 54 | 0.586 | -0.181 | 0.706 | -0.146 | 0.695 | -0.156 |
| 11-20 | 171 | 0.542 | -0.043 | 0.643 | 0.161 | 0.623 | 0.132 |
| >30 | 52 | 0.510 | 0.316 | 0.705 | 0.570 | 0.678 | 0.515 |
| 21-30 | 164 | 0.474 | 0.112 | 0.592 | 0.301 | 0.578 | 0.247 |

Huber ridge's largest group MAE here is <=10 (0.586 s, n=54); its smallest reported group MAE is 21-30 (0.474 s). Bias is mean prediction minus actual, so positive values indicate predictions that are higher than observed target deltas.

### Pit-in lap

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| >45 | 35 | 0.633 | 0.312 | 0.760 | 0.644 | 0.732 | 0.592 |
| <=15 | 121 | 0.570 | -0.093 | 0.637 | -0.065 | 0.631 | -0.064 |
| 16-30 | 149 | 0.517 | 0.065 | 0.633 | 0.237 | 0.620 | 0.197 |
| 31-45 | 136 | 0.445 | 0.060 | 0.616 | 0.358 | 0.586 | 0.287 |

Huber ridge's largest group MAE here is >45 (0.633 s, n=35); its smallest reported group MAE is 31-45 (0.445 s). Bias is mean prediction minus actual, so positive values indicate predictions that are higher than observed target deltas.

### Pit-window yellow

| group | n | Huber MAE (s) | Huber bias (s) | B1 MAE (s) | B1 bias (s) | E2 MAE (s) | E2 bias (s) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| no | 429 | 0.514 | 0.032 | 0.639 | 0.220 | 0.622 | 0.181 |

Huber ridge's largest group MAE here is no (0.514 s, n=429); its smallest reported group MAE is no (0.514 s). Bias is mean prediction minus actual, so positive values indicate predictions that are higher than observed target deltas.

## Too few stops to rank

These groups have fewer than 20 events and are shown descriptively, not ranked.

| dimension | group | n | Huber MAE (s) | B1 MAE (s) | E2 MAE (s) |
| --- | --- | --- | --- | --- | --- |
| compound_transition | MEDIUM->SOFT | 18 | 0.501 | 0.580 | 0.586 |
| compound_transition | HARD->SOFT | 16 | 0.404 | 0.824 | 0.721 |
| compound_transition | MEDIUM->MEDIUM | 16 | 0.480 | 0.617 | 0.616 |
| circuit | Monaco Grand Prix | 6 | 1.651 | 2.133 | 2.082 |
| circuit | Qatar Grand Prix | 2 | 1.143 | 1.413 | 1.505 |
| circuit | British Grand Prix | 1 | 0.627 | 1.631 | 1.600 |
| circuit | Azerbaijan Grand Prix | 15 | 0.554 | 0.485 | 0.493 |
| circuit | Abu Dhabi Grand Prix | 12 | 0.554 | 0.513 | 0.517 |
| circuit | Chinese Grand Prix | 18 | 0.454 | 0.675 | 0.643 |
| circuit | Saudi Arabian Grand Prix | 5 | 0.416 | 0.455 | 0.484 |
| circuit | Mexico City Grand Prix | 17 | 0.414 | 0.506 | 0.492 |
| circuit | United States Grand Prix | 16 | 0.408 | 0.414 | 0.424 |
| circuit | Miami Grand Prix | 8 | 0.332 | 0.487 | 0.487 |
| pit_window_yellow | yes | 12 | 0.688 | 0.643 | 0.615 |

On pit-window-yellow events, Huber ridge loses to both B1 and E2: MAE is 0.688 s versus 0.643 s and 0.615 s, respectively. This group has only n=12, so it is too small to rank confidently.

## Negative out-lap data check

Across all 2024 feature rows, 2 stops have an out-lap faster than the preceding-stint mean. This is report-only: no events are filtered or excluded. Lap-level details are also saved in [phase15_negative_outlaps.csv](../results/phase15_negative_outlaps.csv).

### 2024_monaco_grand_prix_BOT_pit_15_16

Out-lap vs preceding-stint mean: -1.351 s; pit-in lap 15. Prior-stint laps: lap 2=116.358s [SC/VSC; status 41]; lap 3=89.743s [no SC/VSC/yellow/red flag; status 1]; lap 4=83.386s [no SC/VSC/yellow/red flag; status 1]; lap 5=83.636s [no SC/VSC/yellow/red flag; status 1]; lap 6=82.868s [no SC/VSC/yellow/red flag; status 1]; lap 7=82.832s [no SC/VSC/yellow/red flag; status 1]; lap 8=82.249s [no SC/VSC/yellow/red flag; status 1]; lap 9=81.715s [no SC/VSC/yellow/red flag; status 1]; lap 10=81.947s [no SC/VSC/yellow/red flag; status 1]; lap 11=81.547s [no SC/VSC/yellow/red flag; status 1]; lap 12=81.328s [no SC/VSC/yellow/red flag; status 1]; lap 13=81.540s [no SC/VSC/yellow/red flag; status 1]; lap 14=81.221s [no SC/VSC/yellow/red flag; status 1]; lap 15=97.899s [no SC/VSC/yellow/red flag; status 1]

### 2024_monaco_grand_prix_SAR_pit_57_58

Out-lap vs preceding-stint mean: -1.559 s; pit-in lap 57. Prior-stint laps: lap 2=121.235s [SC/VSC; status 41]; lap 3=90.077s [no SC/VSC/yellow/red flag; status 1]; lap 4=83.682s [no SC/VSC/yellow/red flag; status 1]; lap 5=83.674s [no SC/VSC/yellow/red flag; status 1]; lap 6=82.739s [no SC/VSC/yellow/red flag; status 1]; lap 7=82.899s [no SC/VSC/yellow/red flag; status 1]; lap 8=82.221s [no SC/VSC/yellow/red flag; status 1]; lap 9=81.679s [no SC/VSC/yellow/red flag; status 1]; lap 10=81.944s [no SC/VSC/yellow/red flag; status 1]; lap 11=81.492s [no SC/VSC/yellow/red flag; status 1]; lap 12=81.404s [no SC/VSC/yellow/red flag; status 1]; lap 13=81.499s [no SC/VSC/yellow/red flag; status 1]; lap 14=81.219s [no SC/VSC/yellow/red flag; status 1]; lap 15=81.340s [no SC/VSC/yellow/red flag; status 1]; lap 16=80.646s [no SC/VSC/yellow/red flag; status 1]; lap 17=81.016s [no SC/VSC/yellow/red flag; status 1]; lap 18=81.031s [no SC/VSC/yellow/red flag; status 1]; lap 19=81.221s [no SC/VSC/yellow/red flag; status 1]; lap 20=80.853s [no SC/VSC/yellow/red flag; status 1]; lap 21=80.849s [no SC/VSC/yellow/red flag; status 1]; lap 22=80.897s [no SC/VSC/yellow/red flag; status 1]; lap 23=80.593s [no SC/VSC/yellow/red flag; status 1]; lap 24=80.395s [no SC/VSC/yellow/red flag; status 1]; lap 25=80.903s [no SC/VSC/yellow/red flag; status 1]; lap 26=80.929s [no SC/VSC/yellow/red flag; status 1]; lap 27=81.231s [no SC/VSC/yellow/red flag; status 1]; lap 28=81.604s [no SC/VSC/yellow/red flag; status 1]; lap 29=81.334s [no SC/VSC/yellow/red flag; status 1]; lap 30=80.840s [no SC/VSC/yellow/red flag; status 1]; lap 31=80.775s [no SC/VSC/yellow/red flag; status 1]; lap 32=80.797s [no SC/VSC/yellow/red flag; status 1]; lap 33=80.530s [no SC/VSC/yellow/red flag; status 1]; lap 34=80.738s [no SC/VSC/yellow/red flag; status 1]; lap 35=80.584s [no SC/VSC/yellow/red flag; status 1]; lap 36=81.134s [no SC/VSC/yellow/red flag; status 1]; lap 37=81.404s [no SC/VSC/yellow/red flag; status 1]; lap 38=81.131s [no SC/VSC/yellow/red flag; status 1]; lap 39=81.273s [no SC/VSC/yellow/red flag; status 1]; lap 40=81.780s [no SC/VSC/yellow/red flag; status 1]; lap 41=84.378s [no SC/VSC/yellow/red flag; status 1]; lap 42=81.870s [no SC/VSC/yellow/red flag; status 1]; lap 43=80.552s [no SC/VSC/yellow/red flag; status 1]; lap 44=79.511s [no SC/VSC/yellow/red flag; status 1]; lap 45=80.720s [no SC/VSC/yellow/red flag; status 1]; lap 46=80.124s [no SC/VSC/yellow/red flag; status 1]; lap 47=79.888s [no SC/VSC/yellow/red flag; status 1]; lap 48=80.970s [no SC/VSC/yellow/red flag; status 1]; lap 49=83.966s [no SC/VSC/yellow/red flag; status 1]; lap 50=80.292s [no SC/VSC/yellow/red flag; status 1]; lap 51=81.817s [yellow; status 12]; lap 52=80.780s [no SC/VSC/yellow/red flag; status 1]; lap 53=81.318s [no SC/VSC/yellow/red flag; status 1]; lap 54=82.289s [no SC/VSC/yellow/red flag; status 1]; lap 55=80.342s [no SC/VSC/yellow/red flag; status 1]; lap 56=81.474s [no SC/VSC/yellow/red flag; status 1]; lap 57=97.746s [no SC/VSC/yellow/red flag; status 1]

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

## Early-stopping split and best epochs

| model | stopping races | best epochs by seed |
| --- | --- | --- |
| MLP | 2024_united_states_grand_prix, 2024_mexico_city_grand_prix, 2024_las_vegas_grand_prix, 2024_qatar_grand_prix, 2024_abu_dhabi_grand_prix | {"0": 28, "1": 35, "2": 29, "3": 21, "4": 32} |
| E2 event LSTM | 2024_united_states_grand_prix, 2024_mexico_city_grand_prix, 2024_las_vegas_grand_prix, 2024_qatar_grand_prix, 2024_abu_dhabi_grand_prix | {"0": 7, "1": 8, "2": 4, "3": 8, "4": 3} |
| RNN V4 rollout | 2024_united_states_grand_prix, 2024_mexico_city_grand_prix, 2024_las_vegas_grand_prix, 2024_qatar_grand_prix, 2024_abu_dhabi_grand_prix | {"0": 10, "1": 8, "2": 5, "3": 3, "4": 2} |
| LSTM V4 rollout | 2024_united_states_grand_prix, 2024_mexico_city_grand_prix, 2024_las_vegas_grand_prix, 2024_qatar_grand_prix, 2024_abu_dhabi_grand_prix | {"0": 5, "1": 3, "2": 3, "3": 7, "4": 3} |

The five 2024 races are absent from each model's fit races; the split is race-disjoint. Preprocessors were fit on the corresponding remaining fit rows, not on stopping rows.

## Exp2 training times

| model | training_time_seconds | fit_mode | seed_count |
| --- | --- | --- | --- |
| Huber ridge | 0.107 | fixed-alpha Huber ridge | 0 |
| B1 | 0.000 | combined-target median | 0 |
| MLP | 2.264 | early stopping on 2024 last 5 races | 5 |
| E1 event ridge | 0.008 | fixed-alpha LapRidge | 0 |
| E2 event LSTM | 1.587 | early stopping on 2024 last 5 races | 5 |
| RNN V4 rollout | 27.019 | early stopping on 2024 last 5 races | 5 |
| LSTM V4 rollout | 159.586 | early stopping on 2024 last 5 races | 5 |
| BL-E2 | 0.000 | frozen-weight component blend | 0 |
| BL-RNN | 0.000 | frozen-weight component blend | 0 |

Times cover model fitting or baseline/blend construction for each frozen entry; seed_count records the number of neural members fitted. All exp2 weights were built from 2023 and 2024 inputs only. Early-stopped models fit preprocessing on training rows only; the held-out stopping races do not influence transform statistics.
