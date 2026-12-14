# Phase 13.5: Model X-Ray

## PyTorch reference

| Comparison | Largest absolute difference |
|---|---:|
| RNN hidden state | 1.665e-16 |
| RNN output | 6.939e-18 |
| RNN gradient Wx | 2.168e-19 |
| RNN gradient Wh | 1.735e-18 |
| RNN gradient bh | 3.253e-19 |
| RNN gradient Wo | 5.551e-17 |
| RNN gradient bo | 0.000e+00 |
| LSTM hidden state | 5.551e-17 |
| LSTM cell state | 2.220e-16 |
| LSTM output | 1.735e-18 |
| LSTM gradient Wx_i | 2.168e-19 |
| LSTM gradient Wh_i | 1.084e-19 |
| LSTM gradient b_i | 2.711e-20 |
| LSTM gradient Wx_f | 8.674e-19 |
| LSTM gradient Wh_f | 1.735e-18 |
| LSTM gradient b_f | 5.421e-20 |
| LSTM gradient Wx_g | 8.674e-19 |
| LSTM gradient Wh_g | 1.735e-18 |
| LSTM gradient b_g | 2.168e-19 |
| LSTM gradient Wx_o | 0.000e+00 |
| LSTM gradient Wh_o | 1.735e-18 |
| LSTM gradient b_o | 1.626e-19 |
| LSTM gradient Wo | 5.551e-17 |
| LSTM gradient bo | 5.551e-17 |

## Phase 13.1 prediction reproduction

          model   prediction_column  largest_absolute_difference
    Huber ridge         huber_ridge                 6.661338e-16
            MLP                 mlp                 8.881784e-16
 RNN V4 rollout         rnn_variant                 2.220446e-16
LSTM V4 rollout             lstm_v4                 2.220446e-16
  E2 event LSTM event_sequence_lstm                 2.220446e-16

The last-history-lap sensitivity rebuild uses the Phase 07 feature builder; the changed previous_mean_pace is +0.166666666667 s per event.


## Showcase events

                              event_id                          reason  actual_target  B1_prediction  Huber ridge_prediction  MLP_prediction  RNN rollout_prediction  LSTM rollout_prediction  rnn_lap1  rnn_lap2  lstm_lap1  lstm_lap2
  2024_monaco_grand_prix_SAR_pit_57_58             largest_actual_gain      -5.781333      -1.292333               -2.387545       -1.793653               -1.410411                -1.143520 79.812551 79.770353  80.204129  80.260953
 2024_italian_grand_prix_PER_pit_35_36            smallest_actual_gain       1.130667      -1.292333               -1.052446       -1.253339               -0.804356                -0.610520 82.565446 82.856336  82.846503  83.164681
2024_austrian_grand_prix_STR_pit_20_21               closest_to_median      -1.465167      -1.292333               -1.088138       -1.218550               -0.980780                -0.799530 71.356610 71.619198  71.687400  72.098350
   2024_miami_grand_prix_GAS_pit_12_13          most_common_transition      -1.291167      -1.292333               -1.225527       -1.226902               -0.911317                -0.743021 93.329732 93.671059  93.448527  94.023059
 2024_spanish_grand_prix_TSU_pit_44_45                 new_soft_median      -1.637500      -1.292333               -3.002226       -2.316894               -0.668552                -0.501998 81.239999 81.708951  81.427664  82.076019
  2024_monaco_grand_prix_ZHO_pit_70_71 largest_huber_lstm_disagreement      -4.110333      -1.292333               -4.117537       -2.832873               -0.800144                -0.564343 80.803319 81.542445  81.007347  81.957460

### 2024_monaco_grand_prix_SAR_pit_57_58
largest actual gain: actual target -5.781 s; B1 -1.292 s, Huber ridge -2.388 s, MLP -1.794 s, RNN -1.410 s, and LSTM -1.144 s.
### 2024_italian_grand_prix_PER_pit_35_36
smallest actual gain: actual target 1.131 s; B1 -1.292 s, Huber ridge -1.052 s, MLP -1.253 s, RNN -0.804 s, and LSTM -0.611 s.
### 2024_austrian_grand_prix_STR_pit_20_21
closest to median: actual target -1.465 s; B1 -1.292 s, Huber ridge -1.088 s, MLP -1.219 s, RNN -0.981 s, and LSTM -0.800 s.
### 2024_miami_grand_prix_GAS_pit_12_13
most common transition: actual target -1.291 s; B1 -1.292 s, Huber ridge -1.226 s, MLP -1.227 s, RNN -0.911 s, and LSTM -0.743 s.
### 2024_spanish_grand_prix_TSU_pit_44_45
new soft median: actual target -1.638 s; B1 -1.292 s, Huber ridge -3.002 s, MLP -2.317 s, RNN -0.669 s, and LSTM -0.502 s.
### 2024_monaco_grand_prix_ZHO_pit_70_71
largest huber lstm disagreement: actual target -4.110 s; B1 -1.292 s, Huber ridge -4.118 s, MLP -2.833 s, RNN -0.800 s, and LSTM -0.564 s.
## Sensitivity

             perturbation  Huber ridge       MLP  RNN rollout  LSTM rollout
       old_tyre_age_plus5    -0.017378 -0.006612    -0.020558     -0.029201
      old_tyre_age_plus10    -0.034756 -0.013347    -0.035083     -0.051967
        new_compound_SOFT    -0.041419 -0.012898     0.009821      0.065875
        new_compound_HARD     0.005336 -0.002808     0.017990     -0.030485
last_history_lap_plus0_5s    -0.103384 -0.074305     0.027596      0.027496
 track_temperature_plus5c     0.028960  0.008956     0.025688      0.021019

## Plain conclusion

The linear ridge model responds smoothly through standardized event features, the MLP adds nonlinear corrections, and recurrent rollouts depend on both history state and synthetic lap-one propagation.

## Figures

- `reports/figures/xray_2024_austrian_grand_prix_STR_pit_20_21_laps.png`
- `reports/figures/xray_2024_austrian_grand_prix_STR_pit_20_21_lstm_gates.png`
- `reports/figures/xray_2024_austrian_grand_prix_STR_pit_20_21_ridge.png`
- `reports/figures/xray_2024_austrian_grand_prix_STR_pit_20_21_rnn_hidden.png`
- `reports/figures/xray_2024_italian_grand_prix_PER_pit_35_36_laps.png`
- `reports/figures/xray_2024_italian_grand_prix_PER_pit_35_36_lstm_gates.png`
- `reports/figures/xray_2024_italian_grand_prix_PER_pit_35_36_ridge.png`
- `reports/figures/xray_2024_italian_grand_prix_PER_pit_35_36_rnn_hidden.png`
- `reports/figures/xray_2024_miami_grand_prix_GAS_pit_12_13_laps.png`
- `reports/figures/xray_2024_miami_grand_prix_GAS_pit_12_13_lstm_gates.png`
- `reports/figures/xray_2024_miami_grand_prix_GAS_pit_12_13_ridge.png`
- `reports/figures/xray_2024_miami_grand_prix_GAS_pit_12_13_rnn_hidden.png`
- `reports/figures/xray_2024_monaco_grand_prix_SAR_pit_57_58_laps.png`
- `reports/figures/xray_2024_monaco_grand_prix_SAR_pit_57_58_lstm_gates.png`
- `reports/figures/xray_2024_monaco_grand_prix_SAR_pit_57_58_ridge.png`
- `reports/figures/xray_2024_monaco_grand_prix_SAR_pit_57_58_rnn_hidden.png`
- `reports/figures/xray_2024_monaco_grand_prix_ZHO_pit_70_71_laps.png`
- `reports/figures/xray_2024_monaco_grand_prix_ZHO_pit_70_71_lstm_gates.png`
- `reports/figures/xray_2024_monaco_grand_prix_ZHO_pit_70_71_ridge.png`
- `reports/figures/xray_2024_monaco_grand_prix_ZHO_pit_70_71_rnn_hidden.png`
- `reports/figures/xray_2024_spanish_grand_prix_TSU_pit_44_45_laps.png`
- `reports/figures/xray_2024_spanish_grand_prix_TSU_pit_44_45_lstm_gates.png`
- `reports/figures/xray_2024_spanish_grand_prix_TSU_pit_44_45_ridge.png`
- `reports/figures/xray_2024_spanish_grand_prix_TSU_pit_44_45_rnn_hidden.png`
- `reports/figures/xray_sensitivity.png`
- `reports/figures/xray_tyre_age_dependence.png`