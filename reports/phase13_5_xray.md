# Phase 13.5: Model X-Ray

## PyTorch reference

| Comparison | Largest absolute difference |
|---|---:|
| RNN hidden state | 4.163e-16 |
| RNN output | 1.735e-18 |
| RNN gradients | 5.551e-17 |
| LSTM hidden state | 2.776e-17 |
| LSTM cell state | 1.110e-16 |
| LSTM output | 1.735e-18 |
| LSTM gradients | 2.776e-17 |

## Showcase events

                              event_id                          reason  actual_target  B1_prediction  Huber ridge_prediction  MLP_prediction  RNN rollout_prediction  LSTM rollout_prediction  rnn_lap1  rnn_lap2  lstm_lap1  lstm_lap2
  2024_monaco_grand_prix_SAR_pit_57_58             largest_actual_gain      -5.781333      -1.292333               -2.445902       -1.793653               -1.410411                -1.143520 79.812551 79.770353  80.204129  80.260953
 2024_italian_grand_prix_PER_pit_35_36            smallest_actual_gain       1.130667      -1.292333               -0.970823       -1.253339               -0.804356                -0.610520 82.565446 82.856336  82.846503  83.164681
2024_austrian_grand_prix_STR_pit_20_21               closest_to_median      -1.465167      -1.292333               -0.979493       -1.218550               -0.980780                -0.799530 71.356610 71.619198  71.687400  72.098350
   2024_miami_grand_prix_GAS_pit_12_13          most_common_transition      -1.291167      -1.292333               -1.130531       -1.226902               -0.911317                -0.743021 93.329732 93.671059  93.448527  94.023059
 2024_spanish_grand_prix_TSU_pit_44_45                 new_soft_median      -1.637500      -1.292333               -3.459056       -2.316894               -0.668552                -0.501998 81.239999 81.708951  81.427664  82.076019
  2024_monaco_grand_prix_ZHO_pit_70_71 largest_huber_lstm_disagreement      -4.110333      -1.292333               -4.560213       -2.832873               -0.800144                -0.564343 80.803319 81.542445  81.007347  81.957460

### 2024_monaco_grand_prix_SAR_pit_57_58
largest actual gain: actual target -5.781 s; B1 -1.292 s, Huber ridge -2.446 s, MLP -1.794 s, RNN -1.410 s, and LSTM -1.144 s.
### 2024_italian_grand_prix_PER_pit_35_36
smallest actual gain: actual target 1.131 s; B1 -1.292 s, Huber ridge -0.971 s, MLP -1.253 s, RNN -0.804 s, and LSTM -0.611 s.
### 2024_austrian_grand_prix_STR_pit_20_21
closest to median: actual target -1.465 s; B1 -1.292 s, Huber ridge -0.979 s, MLP -1.219 s, RNN -0.981 s, and LSTM -0.800 s.
### 2024_miami_grand_prix_GAS_pit_12_13
most common transition: actual target -1.291 s; B1 -1.292 s, Huber ridge -1.131 s, MLP -1.227 s, RNN -0.911 s, and LSTM -0.743 s.
### 2024_spanish_grand_prix_TSU_pit_44_45
new soft median: actual target -1.638 s; B1 -1.292 s, Huber ridge -3.459 s, MLP -2.317 s, RNN -0.669 s, and LSTM -0.502 s.
### 2024_monaco_grand_prix_ZHO_pit_70_71
largest huber lstm disagreement: actual target -4.110 s; B1 -1.292 s, Huber ridge -4.560 s, MLP -2.833 s, RNN -0.800 s, and LSTM -0.564 s.
## Sensitivity

             perturbation  Huber ridge       MLP  RNN rollout  LSTM rollout
       old_tyre_age_plus5    -0.054346 -0.006612    -0.020558     -0.029201
      old_tyre_age_plus10    -0.108692 -0.013347    -0.035083     -0.051967
        new_compound_SOFT    -0.044096 -0.012898     0.009821      0.065875
        new_compound_HARD     0.003976 -0.002808     0.017990     -0.030485
last_history_lap_plus0_5s     0.000000  0.000000     0.027596      0.027496
 track_temperature_plus5c     0.049278  0.008956     0.025688      0.021019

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