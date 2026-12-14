# Phase 13: Rollout Diagnostics, RNN Variants, LSTM and Event Sequence

## Diagnostics

            model      bias  step1_mae  step2_mae  step1_signed_error  step2_signed_error  teacher_forced_mae  rebound_window_count  rebound_window_share  event_mae
       rollout_l1 -0.390353        NaN        NaN                 NaN                 NaN                 NaN                   367               0.02656   0.856535
rollout_lap_ridge  0.441731        NaN        NaN                 NaN                 NaN                 NaN                   367               0.02656   0.807537
      rollout_rnn  0.352904   0.684555   0.726944            0.170134            0.364824            0.299672                   367               0.02656   0.782865

## RNN variants

variant  validation_event_mae  mae_2024  mae_ci_low  mae_ci_high  paired_vs_b1  paired_vs_huber     bias  lap5_mae
     V0              0.757712  0.802178    0.681389     0.920331      0.163249         0.283877 0.408738  0.810290
     V1              0.752301  0.835236    0.710516     0.953790      0.196307         0.316935 0.505334  0.848161
     V2              0.726615  0.770101    0.652127     0.888446      0.131172         0.251800 0.341669  0.783037
     V3              0.652322  0.657773    0.567735     0.745585      0.018844         0.139472 0.266709  0.733186
     V4              0.614503  0.683058    0.580087     0.780377      0.044129         0.164757 0.399913  0.727491

Chosen variant: V4

## LSTM

design  hidden_units  weight_decay  validation_mae  mae_2024  mae_ci_low  mae_ci_high  paired_vs_b1  paired_vs_huber     bias
    V0            32        0.0001        0.330413  0.808643    0.688094     0.926167      0.169714         0.290342 0.422464
    V4            16        0.0010        0.346454  0.747598    0.641283     0.847596      0.108669         0.229297 0.534634

## Event sequence

         model lambda  mae_2024     bias  hidden_units  weight_decay  validation_mae
E1_event_ridge    100  0.588079 0.171265           NaN           NaN             NaN
 E2_event_lstm    N/A  0.621626 0.184632           8.0         0.001        0.454917

## No-mandated final sequence-model check

Final chosen variant V4, retrained without 2023 Qatar: 0.7066 s MAE on 2024.
This is the meaningful 2024 no-mandated setting for sequence models.

## LSTM gradient maxima

| Tensor | Before fix | After fix |
|---|---:|---:|
| Wx_i | 2.340880e-08 | 1.786915e-09 |
| Wh_i | 6.038464e-09 | 1.537232e-09 |
| b_i | 2.382823e-07 | 9.903754e-08 |
| Wx_f | 3.160424e-08 | 2.735150e-09 |
| Wh_f | 2.226226e-08 | 8.993111e-10 |
| b_f | 1.175646e-06 | 5.566764e-08 |
| Wx_g | 7.438278e-09 | 8.476612e-10 |
| Wh_g | 5.496181e-08 | 2.351307e-09 |
| b_g | 1.806989e-07 | 7.245215e-09 |
| Wx_o | 1.008035e-06 | 2.056446e-08 |
| Wh_o | 1.084747e-08 | 4.963267e-10 |
| b_o | 7.367022e-08 | 4.839657e-08 |
| Wo | 3.140986e-09 | 8.302984e-11 |
| bo | 2.686357e-09 | 2.145413e-10 |

## Old vs new Phase 13 numbers

| Model | 773b504 MAE | Phase 13.1 MAE | Change |
|---|---:|---:|---:|
| RNN V0 | 0.8022 s | 0.8022 s | unchanged |
| RNN V4 | 0.6831 s | 0.6831 s | unchanged |
| LSTM V0 | 0.7968 s | 0.8086 s | changed after corrected training |
| LSTM V4 | 0.7498 s | 0.7476 s | changed after corrected training |
| Event E1 ridge | 0.5881 s | 0.5881 s | unchanged |
| Event E2 LSTM | unavailable | 0.6216 s | added |

## Runtimes

- RNN variants: 44.46 s
- LSTM: 564.83 s
- Total: 649.39 s
