# Phase 09: Baseline Results

## Setup A: leave-one-race-out 2023

B3 circuit prior is skipped because its prior fields are unavailable in 2023.

### exclude_mandated=False

| Baseline | n | MAE | MAE 95% CI | RMSE | Median AE | Within 0.25 s | Within 0.5 s | Within 1.0 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0_zero | 349 | 1.3877 s | [1.2194, 1.5596] s | 1.5397 s | 1.2923 s | 0.0430 | 0.0774 | 0.2779 |
| B1_median | 349 | 0.5406 s | [0.4574, 0.6384] s | 0.7177 s | 0.4268 s | 0.3410 | 0.5845 | 0.8367 |
| B2_transition | 349 | 0.5654 s | [0.4814, 0.6553] s | 0.7358 s | 0.4545 s | 0.3238 | 0.5330 | 0.8309 |
| B4_race_context | 349 | 0.5500 s | [0.4775, 0.6400] s | 0.7090 s | 0.4340 s | 0.3037 | 0.5559 | 0.8367 |

### exclude_mandated=True

| Baseline | n | MAE | MAE 95% CI | RMSE | Median AE | Within 0.25 s | Within 0.5 s | Within 1.0 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0_zero | 324 | 1.4274 s | [1.2715, 1.5926] s | 1.5715 s | 1.3289 s | 0.0278 | 0.0648 | 0.2500 |
| B1_median | 324 | 0.5169 s | [0.4448, 0.6113] s | 0.6816 s | 0.4208 s | 0.3549 | 0.5895 | 0.8642 |
| B2_transition | 324 | 0.5409 s | [0.4599, 0.6313] s | 0.6998 s | 0.4208 s | 0.3241 | 0.5556 | 0.8519 |
| B4_race_context | 324 | 0.5398 s | [0.4739, 0.6254] s | 0.6916 s | 0.4282 s | 0.3025 | 0.5556 | 0.8549 |

## Setup B: 2023 train -> 2024 evaluate

### exclude_mandated=False

| Baseline | n | MAE | MAE 95% CI | RMSE | Median AE | Within 0.25 s | Within 0.5 s | Within 1.0 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0_zero | 441 | 1.5307 s | [1.3686, 1.6737] s | 1.7269 s | 1.4652 s | 0.0567 | 0.0907 | 0.2336 |
| B1_median | 441 | 0.6389 s | [0.5472, 0.7260] s | 0.8564 s | 0.4803 s | 0.2834 | 0.5102 | 0.7800 |
| B2_transition | 441 | 0.6341 s | [0.5462, 0.7196] s | 0.8460 s | 0.5003 s | 0.2834 | 0.4989 | 0.7959 |
| B3_circuit_prior | 441 | 0.6336 s | [0.5257, 0.7588] s | 0.8913 s | 0.4593 s | 0.3016 | 0.5351 | 0.8073 |
| B4_race_context | 441 | 0.6341 s | [0.5513, 0.7160] s | 0.8293 s | 0.4955 s | 0.2698 | 0.5057 | 0.7755 |

### exclude_mandated=True

| Baseline | n | MAE | MAE 95% CI | RMSE | Median AE | Within 0.25 s | Within 0.5 s | Within 1.0 s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| B0_zero | 441 | 1.5307 s | [1.3686, 1.6737] s | 1.7269 s | 1.4652 s | 0.0567 | 0.0907 | 0.2336 |
| B1_median | 441 | 0.6317 s | [0.5430, 0.7170] s | 0.8475 s | 0.4731 s | 0.2902 | 0.5215 | 0.7800 |
| B2_transition | 441 | 0.6270 s | [0.5403, 0.7111] s | 0.8359 s | 0.4788 s | 0.2902 | 0.5125 | 0.7982 |
| B3_circuit_prior | 441 | 0.6317 s | [0.5243, 0.7570] s | 0.8892 s | 0.4647 s | 0.3039 | 0.5351 | 0.8095 |
| B4_race_context | 441 | 0.6349 s | [0.5512, 0.7166] s | 0.8299 s | 0.4925 s | 0.2721 | 0.5057 | 0.7755 |

## Plain reading

Best in the full Setup B is **B3_circuit_prior** at 0.6336 s MAE [0.5257, 0.7588] s.
The no-Qatar setup ranks **B2_transition** first at 0.6270 s MAE [0.5403, 0.7111] s.
The Setup B CI overlap check is yes.
The full-setup ranking is B3_circuit_prior, B2_transition, B4_race_context, B1_median, B0_zero; the no-Qatar ranking is B2_transition, B1_median, B3_circuit_prior, B4_race_context, B0_zero.

## Phase 10 bar

Every later model must beat B3_circuit_prior on Setup B: 0.6336 s MAE [0.5257, 0.7588] s.
