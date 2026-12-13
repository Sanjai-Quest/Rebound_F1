# Phase 10: Paired Comparisons, D-005 and Ridge

## D-005 circuit-prior fix

Circuit priors are NaN if either the current race or prior-season race at that circuit has a mandated stint limit. The only event-feature rows whose prior fields changed were Qatar rows in 2024 (prior race was mandated-limited in 2023) and Qatar rows in 2025 (current race is mandated-limited). The 2025 comparison below is structural only; no 2025 target statistics were read or reported.

Old Setup B B3 MAE: 0.6336 s. New Setup B B3 MAE: 0.6359 s.
New B3 versus B1 paired MAE difference: -0.0030 s [-0.0712, 0.0712] s; share of resamples with B3 better: 0.530.

## 2024 shift diagnostics

2023 common-set target: median -1.2923 s, IQR 0.8553 s (Q1=-1.7843, Q3=-0.9290); 2024 common-set target: median -1.4652 s, IQR 0.9747 s (Q1=-1.9968, Q3=-1.0222). B1 mean signed error on 2024 (prediction minus actual) is 0.2239 s.

B1 mean signed error is prediction minus actual; positive values mean it predicts a smaller gain than observed.

| Circuit | n | B1 MAE (s) |
|---|---:|---:|
| monte_carlo | 6 | 2.1329 |
| silverstone | 1 | 1.6305 |
| lusail | 2 | 1.4135 |
| suzuka | 27 | 0.9025 |
| singapore | 20 | 0.8878 |
| las_vegas | 32 | 0.8804 |
| sakhir | 27 | 0.7614 |
| hungaroring | 34 | 0.7611 |
| shanghai | 18 | 0.6748 |
| melbourne | 25 | 0.5930 |
| catalunya | 40 | 0.5814 |
| monza | 24 | 0.5178 |
| yas_marina_circuit | 12 | 0.5127 |
| mexico_city | 17 | 0.5055 |
| spielberg | 40 | 0.5034 |
| miami | 8 | 0.4868 |
| baku | 15 | 0.4850 |
| zandvoort | 26 | 0.4580 |
| jeddah | 5 | 0.4549 |
| austin | 16 | 0.4139 |
| imola | 21 | 0.4047 |
| spa_francorchamps | 25 | 0.3910 |

The common-set median moves by -0.1728 s, while target IQR changes by +0.1193 s; this indicates a level shift rather than a change confined to a few circuits. The highest circuit B1 MAE is 2.1329 s (n=6), versus median circuit MAE 0.5496 s.

## Setup A: nested leave-one-race-out 2023

B3 is omitted because 2023 circuit priors are unavailable. For each outer fold, lambda is selected by inner leave-one-race-out CV on the remaining races.

### with Qatar

| Model | n | MAE [95% CI] (s) | Paired vs B1: diff [95% CI] (s), share better | Paired vs best baseline: diff [95% CI] (s), share better | RMSE (s) | Within 0.5 s |
|---|---:|---|---|---|---:|---:|
| B0_zero | 349 | 1.3877 [1.2255, 1.5613] | 0.8471 [0.6772, 0.9913], 0.000 | 0.8471 [0.6772, 0.9913], 0.000 | 1.5397 | 0.077 |
| B1_median | 349 | 0.5406 [0.4564, 0.6402] | 0.0000 [0.0000, 0.0000], 0.000 | 0.0000 [0.0000, 0.0000], 0.000 | 0.7177 | 0.585 |
| B2_transition | 349 | 0.5654 [0.4797, 0.6604] | 0.0248 [0.0047, 0.0445], 0.009 | 0.0248 [0.0047, 0.0445], 0.009 | 0.7358 | 0.533 |
| B4_race_context | 349 | 0.5500 [0.4793, 0.6362] | 0.0094 [-0.0445, 0.0541], 0.357 | 0.0094 [-0.0445, 0.0541], 0.357 | 0.7090 | 0.556 |
| ridge | 349 | 0.4749 [0.4242, 0.5239] | -0.0657 [-0.1385, -0.0044], 0.985 | -0.0657 [-0.1385, -0.0044], 0.985 | 0.6055 | 0.599 |
| huber_ridge | 349 | 0.4861 [0.4304, 0.5417] | -0.0545 [-0.1217, 0.0053], 0.961 | -0.0545 [-0.1217, 0.0053], 0.961 | 0.6189 | 0.576 |

Selected lambda across outer folds (plain ridge): 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100.
Selected lambda across outer folds (Huber ridge): 100, 100, 100, 100, 100, 100, 100, 100, 100, 30, 100, 30, 100, 100, 100, 100, 100, 100, 100, 100, 100.
Lambda frequency (plain ridge): 100 x 21.
Lambda frequency (Huber ridge): 30 x 2, 100 x 19.

### no Qatar

| Model | n | MAE [95% CI] (s) | Paired vs B1: diff [95% CI] (s), share better | Paired vs best baseline: diff [95% CI] (s), share better | RMSE (s) | Within 0.5 s |
|---|---:|---|---|---|---:|---:|
| B0_zero | 324 | 1.4274 [1.2626, 1.5936] | 0.9106 [0.7743, 1.0226], 0.000 | 0.9106 [0.7743, 1.0226], 0.000 | 1.5715 | 0.065 |
| B1_median | 324 | 0.5169 [0.4436, 0.6106] | 0.0000 [0.0000, 0.0000], 0.000 | 0.0000 [0.0000, 0.0000], 0.000 | 0.6816 | 0.590 |
| B2_transition | 324 | 0.5409 [0.4600, 0.6313] | 0.0241 [0.0018, 0.0458], 0.018 | 0.0241 [0.0018, 0.0458], 0.018 | 0.6998 | 0.556 |
| B4_race_context | 324 | 0.5398 [0.4734, 0.6259] | 0.0230 [-0.0324, 0.0661], 0.183 | 0.0230 [-0.0324, 0.0661], 0.183 | 0.6916 | 0.556 |
| ridge | 324 | 0.4753 [0.4242, 0.5269] | -0.0416 [-0.1000, 0.0058], 0.953 | -0.0416 [-0.1000, 0.0058], 0.953 | 0.5969 | 0.593 |
| huber_ridge | 324 | 0.4782 [0.4240, 0.5367] | -0.0387 [-0.0906, 0.0023], 0.963 | -0.0387 [-0.0906, 0.0023], 0.963 | 0.6027 | 0.593 |

Selected lambda across outer folds (plain ridge): 100, 100, 100, 100, 300, 100, 100, 100, 100, 100, 300, 100, 100, 100, 300, 100, 100, 100, 100, 100.
Selected lambda across outer folds (Huber ridge): 100, 100, 100, 100, 300, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100.
Lambda frequency (plain ridge): 100 x 17, 300 x 3.
Lambda frequency (Huber ridge): 100 x 19, 300 x 1.

## Setup B: 2023 train -> 2024 evaluate

### with Qatar

| Model | n | MAE [95% CI] (s) | Paired vs B1: diff [95% CI] (s), share better | Paired vs best baseline: diff [95% CI] (s), share better | RMSE (s) | Within 0.5 s |
|---|---:|---|---|---|---:|---:|
| B0_zero | 441 | 1.5307 [1.3689, 1.6815] | 0.8917 [0.7605, 1.0126], 0.000 | 0.8965 [0.7701, 1.0124], 0.000 | 1.7269 | 0.091 |
| B1_median | 441 | 0.6389 [0.5517, 0.7292] | 0.0000 [0.0000, 0.0000], 0.000 | 0.0048 [-0.0200, 0.0306], 0.351 | 0.8564 | 0.510 |
| B2_transition | 441 | 0.6341 [0.5486, 0.7247] | -0.0048 [-0.0306, 0.0200], 0.648 | 0.0000 [0.0000, 0.0000], 0.000 | 0.8460 | 0.499 |
| B3_circuit_prior | 441 | 0.6359 [0.5269, 0.7703] | -0.0030 [-0.0712, 0.0712], 0.530 | 0.0018 [-0.0581, 0.0737], 0.479 | 0.8942 | 0.535 |
| B4_race_context | 441 | 0.6341 [0.5505, 0.7195] | -0.0048 [-0.0592, 0.0501], 0.580 | 0.0000 [-0.0561, 0.0584], 0.495 | 0.8293 | 0.506 |
| ridge | 441 | 0.5217 [0.4569, 0.5907] | -0.1172 [-0.1656, -0.0706], 1.000 | -0.1124 [-0.1592, -0.0639], 1.000 | 0.7074 | 0.594 |
| huber_ridge | 441 | 0.5183 [0.4561, 0.5834] | -0.1206 [-0.1664, -0.0774], 1.000 | -0.1158 [-0.1591, -0.0721], 1.000 | 0.7013 | 0.605 |

Chosen lambda: plain ridge `100`; Huber ridge `100`.

### no Qatar

| Model | n | MAE [95% CI] (s) | Paired vs B1: diff [95% CI] (s), share better | Paired vs best baseline: diff [95% CI] (s), share better | RMSE (s) | Within 0.5 s |
|---|---:|---|---|---|---:|---:|
| B0_zero | 439 | 1.5371 [1.3795, 1.6840] | 0.9091 [0.7750, 1.0271], 0.000 | 0.9128 [0.7838, 1.0264], 0.000 | 1.7308 | 0.087 |
| B1_median | 439 | 0.6280 [0.5429, 0.7199] | 0.0000 [0.0000, 0.0000], 0.000 | 0.0037 [-0.0237, 0.0302], 0.406 | 0.8438 | 0.524 |
| B2_transition | 439 | 0.6243 [0.5421, 0.7204] | -0.0037 [-0.0302, 0.0237], 0.594 | 0.0000 [0.0000, 0.0000], 0.000 | 0.8337 | 0.515 |
| B3_circuit_prior | 439 | 0.6305 [0.5175, 0.7710] | 0.0025 [-0.0611, 0.0796], 0.475 | 0.0062 [-0.0520, 0.0776], 0.414 | 0.8891 | 0.538 |
| B4_race_context | 439 | 0.6312 [0.5468, 0.7234] | 0.0032 [-0.0479, 0.0528], 0.458 | 0.0069 [-0.0471, 0.0590], 0.408 | 0.8260 | 0.508 |
| ridge | 439 | 0.5082 [0.4469, 0.5770] | -0.1198 [-0.1708, -0.0755], 1.000 | -0.1161 [-0.1634, -0.0733], 1.000 | 0.6964 | 0.604 |
| huber_ridge | 439 | 0.5087 [0.4484, 0.5771] | -0.1193 [-0.1662, -0.0772], 1.000 | -0.1156 [-0.1598, -0.0761], 1.000 | 0.6940 | 0.601 |

Chosen lambda: plain ridge `100`; Huber ridge `100`.

## Plain ridge conclusion

Ridge vs B1 paired MAE difference is -0.1172 s [-0.1656, -0.0706] s. The interval is entirely below zero: True.

## Setup A feature-group ablation

Ablations use the selected full-model outer-fold lambda to isolate each feature-group removal.

### With Qatar

| Dropped group | n | MAE (s) | Paired difference vs full ridge (s) [95% CI] | Share ablation better |
|---|---:|---:|---|---:|
| tyre | 349 | 0.4688 | -0.0060 [-0.0215, 0.0074] | 0.794 |
| old-stint | 349 | 0.5315 | 0.0566 [0.0185, 0.1012] | 0.000 |
| pit and out-lap | 349 | 0.4767 | 0.0018 [-0.0089, 0.0116] | 0.368 |
| race context | 349 | 0.4721 | -0.0027 [-0.0092, 0.0031] | 0.803 |
| weather | 349 | 0.4754 | 0.0005 [-0.0237, 0.0216] | 0.479 |

### No Qatar

| Dropped group | n | MAE (s) | Paired difference vs full ridge (s) [95% CI] | Share ablation better |
|---|---:|---:|---|---:|
| tyre | 324 | 0.4701 | -0.0052 [-0.0204, 0.0096] | 0.736 |
| old-stint | 324 | 0.5317 | 0.0564 [0.0255, 0.1000] | 0.000 |
| pit and out-lap | 324 | 0.4735 | -0.0018 [-0.0125, 0.0095] | 0.621 |
| race context | 324 | 0.4751 | -0.0002 [-0.0065, 0.0053] | 0.532 |
| weather | 324 | 0.4673 | -0.0080 [-0.0284, 0.0072] | 0.809 |

Fold-specific dropped preprocessing features are recorded in `results/phase10_preprocessing_drops.csv`. In every 2023 training fold, `circuit_prior_n` and `circuit_prior_median_delta` are all-NaN and dropped.

## Largest standardised plain-ridge coefficients

Fit on the full 2023 common set with Setup B lambda `100`.

| Feature | Coefficient (s per standard deviation) |
|---|---:|
| stint_loss_s | -0.209462 |
| humidity | +0.093881 |
| position_at_outlap | -0.078720 |
| previous_std | -0.075318 |
| air_temp | +0.070914 |
| old_stint_deg_slope_s_per_lap | -0.061977 |
| new_tyre_fresh | -0.059333 |
| track_temp | +0.056175 |
| pit_in_lap | -0.054442 |
| pit_window_yellow | +0.051128 |
| race_ctx_median_delta | +0.044274 |
| old_tyre_age | -0.040799 |
| gap_ahead_at_outlap_s | +0.040512 |
| old_is_medium | +0.031792 |
| same_compound | +0.031359 |

Top-five plain readings:

- `stint_loss_s`: higher values associate with a bigger predicted pace gain (negative target means faster).
- `humidity`: higher values associate with a smaller predicted pace gain (negative target means faster).
- `position_at_outlap`: higher values associate with a bigger predicted pace gain (negative target means faster).
- `previous_std`: higher values associate with a bigger predicted pace gain (negative target means faster).
- `air_temp`: higher values associate with a smaller predicted pace gain (negative target means faster).
