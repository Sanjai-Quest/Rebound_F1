# Phase 13: Rollout Diagnostics, RNN Variants, LSTM and Event Sequence

## Diagnostics

            model      bias  step1_mae  step2_mae  step1_signed_error  step2_signed_error  teacher_forced_mae  rebound_window_count  rebound_window_share  event_mae
       rollout_l1 -0.390353        NaN        NaN                 NaN                 NaN                 NaN                   367               0.02656   0.856535
rollout_lap_ridge  0.441731        NaN        NaN                 NaN                 NaN                 NaN                   367               0.02656   0.807537
      rollout_rnn  0.352904        NaN        NaN                 NaN                 NaN                 NaN                   367               0.02656   0.782865

## RNN variants

variant  validation_event_mae  mae_2024  mae_ci_low  mae_ci_high  paired_vs_b1  paired_vs_huber     bias  lap5_mae
     V0              0.757712  0.802178    0.681389     0.920331      0.163249         0.283877 0.408738       NaN
     V1              0.752301  0.835236    0.710516     0.953790      0.196307         0.316935 0.505334       NaN
     V2              0.726615  0.770101    0.652127     0.888446      0.131172         0.251800 0.341669       NaN
     V3              0.652322  0.657773    0.567735     0.745585      0.018844         0.139472 0.266709       NaN
     V4              0.614503  0.683058    0.580087     0.780377      0.044129         0.164757 0.399913       NaN

Chosen variant: V4

## LSTM

design  hidden_units  weight_decay  validation_mae  mae_2024  mae_ci_low  mae_ci_high  paired_vs_b1  paired_vs_huber     bias
    V0            32        0.0001        0.330159  0.796844    0.678318     0.914471      0.157915         0.278543 0.382018
    V4            32        0.0010        0.347152  0.749822    0.639612     0.856070      0.110893         0.231520 0.534513

## Event sequence

         model  lambda  mae_2024     bias
E1_event_ridge     100  0.588079 0.171265

## Runtimes

- RNN variants: 59.60 s
- LSTM: 564.71 s
- Total: 639.00 s
