# Phase 11: Training Utilities, Gradient Checks, MLP

## Part 0 findings

- Old no-Qatar 2024 count: **439**.
- Fixed no-Qatar 2024 count: **441**.
- Removed event_ids from the old name-based filter: `2024_qatar_grand_prix_BOT_pit_24_25`, `2024_qatar_grand_prix_RUS_pit_23_24`.
- Cause: `experiments/run_phase10.py` filtered `_frame()` by `_qatar_grand_prix` after the manifest had already used `race_flags.json`. It was removed; no-Qatar is now race-flag based.
- The 2024 Qatar races have `mandated_stint_limit_laps = null`, so both events remain in the no-mandated set.

## Chosen Setup B configuration

- Hidden units: **16**
- Weight decay: **0.01**
- Selected by the lowest 5-seed average validation MAE on the last 5 2023 races.

## Setup B

### With mandated-limit races

| Model | n | MAE [95% CI] (s) | RMSE (s) | Within 0.5 s | per-seed MAE mean ± std (s) | paired vs B1: diff [CI], share better | paired vs Huber: diff [CI], share better |
|---|---:|---|---:|---:|---|---|---|
| B1 | 441 | 0.6389 [0.5517, 0.7292] | 0.8564 | 0.510 | n/a | 0.0000 [0.0000, 0.0000], 0.000 | 0.1206 [0.0774, 0.1664], 0.000 |
| ridge | 441 | 0.5217 [0.4569, 0.5907] | 0.7074 | 0.594 | n/a | -0.1172 [-0.1656, -0.0706], 1.000 | 0.0034 [-0.0058, 0.0124], 0.239 |
| Huber ridge | 441 | 0.5183 [0.4561, 0.5834] | 0.7013 | 0.605 | n/a | -0.1206 [-0.1664, -0.0774], 1.000 | 0.0000 [0.0000, 0.0000], 0.000 |
| MLP | 441 | 0.5517 [0.4840, 0.6229] | 0.7395 | 0.574 | 0.5727 ± 0.0331 | -0.0873 [-0.1186, -0.0567], 1.000 | 0.0334 [0.0164, 0.0517], 0.000 |

### Without mandated-limit races

| Model | n | MAE [95% CI] (s) | RMSE (s) | Within 0.5 s | per-seed MAE mean ± std (s) | paired vs B1: diff [CI], share better | paired vs Huber: diff [CI], share better |
|---|---:|---|---:|---:|---|---|---|
| B1 | 441 | 0.6317 [0.5467, 0.7209] | 0.8475 | 0.522 | n/a | 0.0000 [0.0000, 0.0000], 0.000 | 0.1202 [0.0766, 0.1655], 0.000 |
| ridge | 441 | 0.5112 [0.4476, 0.5778] | 0.6993 | 0.601 | n/a | -0.1205 [-0.1680, -0.0742], 1.000 | -0.0003 [-0.0063, 0.0049], 0.538 |
| Huber ridge | 441 | 0.5115 [0.4489, 0.5788] | 0.6967 | 0.599 | n/a | -0.1202 [-0.1655, -0.0766], 1.000 | 0.0000 [0.0000, 0.0000], 0.000 |
| MLP | 441 | 0.5525 [0.4834, 0.6279] | 0.7441 | 0.556 | 0.5756 ± 0.0332 | -0.0792 [-0.1077, -0.0526], 1.000 | 0.0410 [0.0169, 0.0663], 0.001 |

## Setup A

### With mandated-limit races

| Model | n | MAE [95% CI] (s) | RMSE (s) | Within 0.5 s | per-seed MAE mean ± std (s) | paired vs B1: diff [CI], share better | paired vs Huber: diff [CI], share better |
|---|---:|---|---:|---:|---|---|---|
| B1 | 349 | 0.5406 [0.4564, 0.6402] | 0.7177 | 0.585 | n/a | 0.0000 [0.0000, 0.0000], 0.000 | 0.0545 [-0.0053, 0.1217], 0.039 |
| ridge | 349 | 0.4749 [0.4242, 0.5239] | 0.6055 | 0.599 | n/a | -0.0657 [-0.1385, -0.0044], 0.985 | -0.0112 [-0.0218, -0.0006], 0.979 |
| Huber ridge | 349 | 0.4861 [0.4304, 0.5417] | 0.6189 | 0.576 | n/a | -0.0545 [-0.1217, 0.0053], 0.961 | 0.0000 [0.0000, 0.0000], 0.000 |
| MLP | 349 | 0.5168 [0.4465, 0.5945] | 0.6651 | 0.605 | 0.5267 ± 0.0153 | -0.0238 [-0.0622, 0.0097], 0.918 | 0.0307 [-0.0188, 0.0804], 0.122 |

### Without mandated-limit races

| Model | n | MAE [95% CI] (s) | RMSE (s) | Within 0.5 s | per-seed MAE mean ± std (s) | paired vs B1: diff [CI], share better | paired vs Huber: diff [CI], share better |
|---|---:|---|---:|---:|---|---|---|
| B1 | 324 | 0.5169 [0.4436, 0.6106] | 0.6816 | 0.590 | n/a | 0.0000 [0.0000, 0.0000], 0.000 | 0.0387 [-0.0023, 0.0906], 0.037 |
| ridge | 324 | 0.4753 [0.4242, 0.5269] | 0.5969 | 0.593 | n/a | -0.0416 [-0.1000, 0.0058], 0.953 | -0.0029 [-0.0184, 0.0111], 0.626 |
| Huber ridge | 324 | 0.4782 [0.4240, 0.5367] | 0.6027 | 0.593 | n/a | -0.0387 [-0.0906, 0.0023], 0.963 | 0.0000 [0.0000, 0.0000], 0.000 |
| MLP | 324 | 0.4766 [0.4163, 0.5516] | 0.6168 | 0.608 | 0.4873 ± 0.0109 | -0.0402 [-0.0849, -0.0114], 0.999 | -0.0015 [-0.0329, 0.0311], 0.561 |

## Training curves

![Phase 11 training curves](figures/phase11_training_curves.png)

## Gradient checks

Largest relative finite-difference errors:

| Parameter tensor | Largest relative error |
|---|---:|
| W1 | 4.273364e-09 |
| b1 | 6.979014e-07 |
| W2 | 1.808487e-09 |
| b2 | 1.439990e-09 |

All tensors pass the required `< 1e-6` threshold.

## Plain conclusion

The MLP beats Huber ridge only if its paired difference is entirely below zero. Setup B result: 0.0334 [0.0164, 0.0517] s.

## Runtime

- Setup B: 62.93 s.
- Setup A: 264.41 s.
- Setup A used the full six-config grid.
