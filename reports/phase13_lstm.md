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

## Runtimes

- RNN variants: 149.69 s
- LSTM: 1243.86 s
- Total: 1453.84 s
