# Phase 12: Lap-Level Models, Vanilla RNN and Rollout

## Part 0 — MLP edge

- Extended choice: H=16, weight decay=0.01, validation MAE=0.4452 s.
- Compared with the Phase 11 edge choice H=16, weight decay=0.01.
- The chosen configuration did not change.

## Sequence preprocessing

| Feature | Training NaN rate |
|---|---:|
| lap_time_s | 0.0000% |
| sector_1_s | 0.0000% |
| sector_2_s | 0.0000% |
| sector_3_s | 0.0000% |
| tyre_age_laps | 0.0000% |
| stint_lap_index | 0.0000% |
| compound_ord | 0.0000% |
| is_soft | 0.0000% |
| is_medium | 0.0000% |
| is_hard | 0.0000% |
| fresh_tyre | 0.0000% |
| lap_number | 0.0000% |
| track_temp_asof | 0.0000% |
| gap_ahead_on_track_s | 0.0000% |
| laps_since_prev_step | 0.0000% |
| track_temp_asof_prev_lap | 0.0000% |

## Lap-level table

| Model | Group | n | MAE [95% CI] (s) |
|---|---|---:|---|
| L0 | overall | 16176 | 0.4235 [0.3889, 0.4592] |
| L0 | jump_0 | 13961 | 0.3811 [0.3466, 0.4198] |
| L0 | jump_1_4 | 1759 | 0.4262 [0.3875, 0.4691] |
| L0 | jump_5 | 456 | 1.7124 [1.5319, 1.8719] |
| L1 | overall | 16176 | 0.3962 [0.3619, 0.4335] |
| L1 | jump_0 | 13961 | 0.3810 [0.3464, 0.4199] |
| L1 | jump_1_4 | 1759 | 0.4256 [0.3867, 0.4682] |
| L1 | jump_5 | 456 | 0.7482 [0.6575, 0.8443] |
| lap_ridge | overall | 16176 | 0.4032 [0.3674, 0.4448] |
| lap_ridge | jump_0 | 13961 | 0.3869 [0.3502, 0.4313] |
| lap_ridge | jump_1_4 | 1759 | 0.4270 [0.3917, 0.4693] |
| lap_ridge | jump_5 | 456 | 0.8106 [0.7112, 0.9071] |
| RNN | overall | 16176 | 0.3978 [0.3628, 0.4371] |
| RNN | jump_0 | 13961 | 0.3819 [0.3463, 0.4230] |
| RNN | jump_1_4 | 1759 | 0.4230 [0.3857, 0.4648] |
| RNN | jump_5 | 456 | 0.7879 [0.6889, 0.8860] |

## Rollout table

| Setting | Model | n | MAE [95% CI] (s) | RMSE (s) | Within 0.5 s | vs B1 | vs Huber | vs lap ridge |
|---|---|---:|---|---:|---:|---|---|---|
| with_mandated | B1 | 441 | 0.6389 [0.5517, 0.7292] | 0.8564 | 0.510 | 0.0000 [0.0000, 0.0000] | 0.1206 [0.0774, 0.1664] | -0.1686 [-0.2259, -0.1162] |
| with_mandated | Huber ridge | 441 | 0.5183 [0.4561, 0.5834] | 0.7013 | 0.605 | -0.1206 [-0.1664, -0.0774] | 0.0000 [0.0000, 0.0000] | -0.2892 [-0.3696, -0.2166] |
| with_mandated | MLP | 441 | 0.5517 [0.4840, 0.6229] | 0.7395 | 0.574 | -0.0873 [-0.1186, -0.0567] | 0.0334 [0.0164, 0.0517] | -0.2559 [-0.3259, -0.1879] |
| with_mandated | rollout_l1 | 441 | 0.8565 [0.7485, 0.9684] | 1.1027 | 0.365 | 0.2176 [0.0977, 0.3384] | 0.3382 [0.2353, 0.4487] | 0.0490 [-0.0723, 0.1804] |
| with_mandated | rollout_lap_ridge | 441 | 0.8075 [0.6864, 0.9276] | 1.1049 | 0.410 | 0.1686 [0.1162, 0.2259] | 0.2892 [0.2166, 0.3696] | 0.0000 [0.0000, 0.0000] |
| with_mandated | rollout_rnn | 441 | 0.7829 [0.6670, 0.9006] | 1.0668 | 0.422 | 0.1439 [0.0876, 0.2019] | 0.2646 [0.1896, 0.3428] | -0.0247 [-0.0484, -0.0015] |
| without_mandated | B1 | 441 | 0.6389 [0.5517, 0.7292] | 0.8564 | 0.510 | 0.0000 [0.0000, 0.0000] | 0.1206 [0.0774, 0.1664] | -0.1686 [-0.2259, -0.1162] |
| without_mandated | Huber ridge | 441 | 0.5183 [0.4561, 0.5834] | 0.7013 | 0.605 | -0.1206 [-0.1664, -0.0774] | 0.0000 [0.0000, 0.0000] | -0.2892 [-0.3696, -0.2166] |
| without_mandated | MLP | 441 | 0.5517 [0.4840, 0.6229] | 0.7395 | 0.574 | -0.0873 [-0.1186, -0.0567] | 0.0334 [0.0164, 0.0517] | -0.2559 [-0.3259, -0.1879] |
| without_mandated | rollout_l1 | 441 | 0.8565 [0.7485, 0.9684] | 1.1027 | 0.365 | 0.2176 [0.0977, 0.3384] | 0.3382 [0.2353, 0.4487] | 0.0490 [-0.0723, 0.1804] |
| without_mandated | rollout_lap_ridge | 441 | 0.8075 [0.6864, 0.9276] | 1.1049 | 0.410 | 0.1686 [0.1162, 0.2259] | 0.2892 [0.2166, 0.3696] | 0.0000 [0.0000, 0.0000] |
| without_mandated | rollout_rnn | 441 | 0.7829 [0.6670, 0.9006] | 1.0668 | 0.422 | 0.1439 [0.0876, 0.2019] | 0.2646 [0.1896, 0.3428] | -0.0247 [-0.0484, -0.0015] |

## Plain rollout approximations

- Lap 1 equals the last history lap plus Δ₁.
- Lap 2 equals predicted lap 1 plus Δ₂.
- The event prediction is their mean minus the mean of the last three history laps.
- Sector splitting for synthetic lap 1 preserves the last history lap's sector proportions.

## RNN gradient checks

| Parameter tensor | Largest relative error |
|---|---:|
| Wx | 7.712965e-08 |
| Wh | 1.099864e-08 |
| bh | 5.137328e-08 |
| Wo | 3.529534e-10 |
| bo | 1.019360e-10 |

## Plain conclusion

The RNN lap-level overall MAE is 0.3978 s; position-5 MAE is 0.7879 s.
Lap-level training and recurrence are compared directly by lap ridge, RNN and event-level ridge in the rollout table.
No Setup A sequence experiment was run because 22 nested folds × the RNN grid × five seeds would be too slow.

## Runtimes

- MLP edge grid: included in total.
- Lap-level models: 568.92 s.
- RNN training alone: 268.33 s.
- Rollout evaluation: 63.43 s.
- Total Phase 12: 650.15 s.
