# REBOUND Phase 06 — Exploratory Data Analysis

2023 target and lap-time analysis only; 2024 is limited to structural completeness and category counts. No 2025 or 2026 data were opened. No predictive model, baseline, or target score was fitted.

## Part A — Event view (2023)

### A1. Event funnel

![eda funnel](figures/eda_funnel.png)

| Stage | Events |
| --- | --- |
| Candidates | 962 |
| Verified swaps | 833 |
| Eligible | 433 |
| Evaluable | 391 |

The 2023 pipeline contains 962 candidate stops and 833 verified tyre swaps. Of 433 eligible events, 391 have evaluable targets; the eligibility/evaluability distinction is preserved.

### A2. Target distribution and extremes

![eda target histogram](figures/eda_target_histogram.png)

| Statistic | Value |
| --- | --- |
| n | 391 |
| mean | -1.3713 |
| median | -1.2873 |
| std | 0.7197 |
| p01 | -3.1978 |
| p05 | -2.5739 |
| p95 | -0.1706 |
| p99 | 0.2195 |
| share_below_zero | 0.9693 |

The target is the mean of the two post-out-lap times minus the mean of the three pre-pit times; negative values are faster post-stop averages. The extreme-event review below checks the five constituent laps against the canonical quality flags; a clean-data check is not proof of a physical explanation.

| Tail | Race | Driver | Pit laps | Five lap times (s) | Target (s) | Assessment | Why |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Most negative | United States Grand Prix | RIC | 47->48 | 103.490, 104.791, 103.429, 99.366, 100.658 | -3.891 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 103.903/100.012 s. |
| Most negative | Bahrain Grand Prix | OCO | 32->33 | 101.181, 99.757, 99.748, 96.797, 96.964 | -3.348 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 100.229/96.880 s. |
| Most negative | Bahrain Grand Prix | MAG | 15->16 | 101.345, 101.654, 101.739, 98.319, 98.274 | -3.283 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 101.579/98.297 s. |
| Most negative | Bahrain Grand Prix | RUS | 13->14 | 100.532, 101.085, 101.112, 97.460, 97.833 | -3.263 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 100.910/97.647 s. |
| Most negative | Hungarian Grand Prix | MAG | 41->42 | 88.558, 86.622, 87.353, 84.544, 84.097 | -3.191 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 87.511/84.320 s. |
| Most negative | Belgian Grand Prix | ALB | 7->8 | 115.004, 115.653, 114.309, 111.937, 111.774 | -3.133 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 114.989/111.856 s. |
| Most negative | Belgian Grand Prix | ALB | 33->34 | 113.203, 112.731, 114.306, 109.841, 110.820 | -3.083 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 113.413/110.331 s. |
| Most negative | Abu Dhabi Grand Prix | SAR | 41->42 | 91.231, 91.989, 91.754, 88.580, 88.645 | -3.046 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 91.658/88.612 s. |
| Most negative | Japanese Grand Prix | ALO | 25->26 | 100.041, 101.023, 99.754, 97.308, 97.203 | -3.017 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 100.273/97.256 s. |
| Most negative | Japanese Grand Prix | OCO | 28->29 | 101.252, 100.552, 100.489, 97.572, 97.978 | -2.989 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 100.764/97.775 s. |
| Most positive | Qatar Grand Prix | LAW | 39->40 | 89.629, 88.730, 88.623, 90.587, 89.784 | 1.191 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 88.994/90.186 s. |
| Most positive | Qatar Grand Prix | RUS | 50->51 | 85.796, 86.121, 85.830, 86.751, 86.476 | 0.698 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 85.916/86.614 s. |
| Most positive | Hungarian Grand Prix | ALO | 20->21 | 85.169, 85.137, 85.078, 85.800, 85.325 | 0.434 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 85.128/85.562 s. |
| Most positive | Hungarian Grand Prix | HAM | 16->17 | 85.053, 85.409, 85.648, 85.766, 85.538 | 0.282 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 85.370/85.652 s. |
| Most positive | Qatar Grand Prix | MAG | 39->40 | 88.017, 87.846, 87.963, 87.150, 89.159 | 0.213 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 87.942/88.155 s. |
| Most positive | United States Grand Prix | MAG | 10->11 | 103.874, 104.096, 103.824, 103.658, 104.629 | 0.212 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 103.931/104.144 s. |
| Most positive | Qatar Grand Prix | VER | 17->18 | 89.123, 88.712, 87.875, 89.076, 88.454 | 0.195 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 88.570/88.765 s. |
| Most positive | Qatar Grand Prix | LEC | 12->13 | 89.942, 89.927, 89.602, 89.362, 90.586 | 0.150 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 89.824/89.974 s. |
| Most positive | Abu Dhabi Grand Prix | HAM | 35->36 | 89.876, 89.774, 89.789, 89.532, 90.373 | 0.139 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 89.813/89.953 s. |
| Most positive | Italian Grand Prix | GAS | 10->11 | 87.210, 87.240, 87.366, 87.431, 87.368 | 0.127 | Plausible racing variation | All five baseline/target laps pass canonical clean-lap checks; the displayed pre/post averages are 87.272/87.399 s. |

### A3. Old-to-new compound transitions

![eda compound transition](figures/eda_compound_transition.png)

| transition | n | median |
| --- | --- | --- |
| SOFT->HARD | 32 | -1.602 |
| HARD->HARD | 64 | -1.532 |
| HARD->MEDIUM | 60 | -1.439 |
| HARD->SOFT | 7 | -1.408 |
| MEDIUM->SOFT | 29 | -1.343 |
| SOFT->MEDIUM | 36 | -1.317 |
| MEDIUM->MEDIUM | 24 | -1.161 |
| SOFT->SOFT | 20 | -1.156 |
| MEDIUM->HARD | 119 | -1.084 |

The boxes summarize evaluable target distributions by compound transition. Groups with fewer than 15 events are marked on the chart and are not interpreted.

### A4. Race distributions and Qatar check

![eda race target](figures/eda_race_target.png)

| Race | n | Target median (s) | Target IQR (s) |
| --- | --- | --- | --- |
| Las Vegas Grand Prix | 2 | -2.475 | 0.046 |
| Japanese Grand Prix | 19 | -2.132 | 0.773 |
| Bahrain Grand Prix | 36 | -2.027 | 1.222 |
| Australian Grand Prix | 2 | -1.621 | 0.896 |
| Spanish Grand Prix | 42 | -1.510 | 0.803 |
| Belgian Grand Prix | 14 | -1.434 | 0.960 |
| Hungarian Grand Prix | 33 | -1.401 | 0.771 |
| Austrian Grand Prix | 23 | -1.355 | 0.597 |
| Dutch Grand Prix | 16 | -1.329 | 0.682 |
| Saudi Arabian Grand Prix | 4 | -1.312 | 0.363 |
| United States Grand Prix | 33 | -1.270 | 0.518 |
| Abu Dhabi Grand Prix | 27 | -1.250 | 0.822 |
| Azerbaijan Grand Prix | 4 | -1.232 | 0.917 |
| British Grand Prix | 8 | -1.186 | 0.447 |
| Italian Grand Prix | 24 | -1.178 | 0.724 |
| São Paulo Grand Prix | 33 | -1.129 | 0.533 |
| Mexico City Grand Prix | 10 | -1.095 | 0.512 |
| Canadian Grand Prix | 8 | -1.036 | 0.299 |
| Miami Grand Prix | 18 | -0.939 | 0.708 |
| Qatar Grand Prix | 30 | -0.790 | 0.969 |
| Monaco Grand Prix | 5 | -0.479 | 1.141 |

Race means account for 25.9% of the population variance in the 391 evaluable targets, using the event-weighted between-race variance divided by total variance.

Qatar's 30 evaluable events have target median -0.790 s and IQR 0.969 s (other races combined: n=361, median -1.329 s, IQR 0.845 s). Qatar had a mandatory maximum of 18 laps per tyre set, so its stops were forced rather than strategic; the events are retained.

![eda qatar tyre age](figures/eda_qatar_tyre_age.png)

Qatar old-tyre-age distribution:

| old_tyre_age | events |
| --- | --- |
| 9 | 1 |
| 13 | 4 |
| 14 | 1 |
| 16 | 1 |
| 17 | 3 |
| 18 | 12 |
| 20 | 8 |

The recorded ages range through 20 laps, with 8 events above the stated 18-lap maximum; check tyre-age metadata semantics for those labels, while retaining the events.

Qatar's target distribution looks different from the aggregate of other races by its median and/or IQR; this is a descriptive contrast, not a reason to exclude it.

### A5. Candidate inputs and target associations

#### Old tyre age at pit-in (laps)

![eda scatter old tyre age](figures/eda_scatter_old_tyre_age.png)

#### Replacement tyre age at out-lap (laps)

![eda scatter replacement tyre age](figures/eda_scatter_replacement_tyre_age.png)

#### Old-stint loss (s)

![eda scatter stint loss s](figures/eda_scatter_stint_loss_s.png)

#### Gap ahead at out-lap (s)

![eda scatter gap ahead at outlap s](figures/eda_scatter_gap_ahead_at_outlap_s.png)

#### Prior race-context median target (s)

![eda scatter race ctx median delta](figures/eda_scatter_race_ctx_median_delta.png)

#### Out-lap track temperature (deg C)

![eda scatter track temp asof](figures/eda_scatter_track_temp_asof.png)

#### Pit-in lap number (lap)

![eda scatter pit in lap](figures/eda_scatter_pit_in_lap.png)

| Feature | n | Spearman rho |
| --- | --- | --- |
| old_tyre_age | 391 | -0.020 |
| replacement_tyre_age | 391 | 0.181 |
| stint_loss_s | 391 | -0.502 |
| gap_ahead_at_outlap_s | 391 | 0.016 |
| race_ctx_median_delta | 348 | 0.240 |
| track_temp_asof | 391 | 0.225 |
| pit_in_lap | 391 | -0.103 |

Spearman correlations use pairwise-complete observations and are descriptive associations only. The race-context median is included only when at least one prior evaluable event exists in that race.

### A6. Fresh versus used replacement sets and pit-window yellow

| Replacement set | n | median |
| --- | --- | --- |
| Fresh | 304 | -1.335 |
| Used | 87 | -1.153 |

| Pit-window yellow | n | Target median (s) |
| --- | --- | --- |
| False | 380 | -1.309 |
| True | 11 | -0.978 |

The yellow=True group has n=11 and median -0.978 s; interpretation is withheld because n<15. The yellow=False group has n=380 and median -1.309 s.

### A7. Team and driver representation

![eda team counts](figures/eda_team_counts.png)

| Team | Events | Share (%) | Over 15% |
| --- | --- | --- | --- |
| Haas F1 Team | 46 | 11.765 | False |
| Alfa Romeo | 43 | 10.997 | False |
| AlphaTauri | 43 | 10.997 | False |
| Red Bull Racing | 42 | 10.742 | False |
| Mercedes | 40 | 10.230 | False |
| Ferrari | 38 | 9.719 | False |
| Aston Martin | 37 | 9.463 | False |
| Alpine | 37 | 9.463 | False |
| Williams | 35 | 8.951 | False |
| McLaren | 30 | 7.673 | False |

![eda driver counts](figures/eda_driver_counts.png)

| Driver | Events |
| --- | --- |
| HUL | 24 |
| VER | 24 |
| MAG | 22 |
| ZHO | 22 |
| GAS | 22 |
| BOT | 21 |
| ALO | 20 |
| HAM | 20 |
| RUS | 20 |
| TSU | 20 |
| SAR | 19 |
| LEC | 19 |
| SAI | 19 |
| PER | 18 |
| STR | 17 |
| ALB | 16 |
| NOR | 16 |
| OCO | 15 |
| PIA | 14 |
| DEV | 9 |
| RIC | 8 |
| LAW | 6 |

The team table marks any team contributing more than 15% of evaluable events. Counts describe sample representation and do not imply performance differences.

## Part B — Lap view (2023)

### B1. Descriptive within-stint noise floor

![eda noise residual histogram](figures/eda_noise_residual_histogram.png)

Quadratic fits: 930 stints with at least 8 clean laps; 18734 residual laps. Residual standard deviation = 1.4714 s; robust sigma (1.4826 x MAD) = 0.3147 s. Implied noise for a 3-lap vs 2-lap average target = 0.2873 s.

This is a descriptive residual benchmark after removing a smooth quadratic trend, not a model score. A future model's errors would also reflect real race variation and feature uncertainty, so this value is not a performance threshold.

### B2. Post-pit warm-up curve

![eda warmup curve](figures/eda_warmup_curve.png)

| Compound | Stint lap index | n | Median offset (s) |
| --- | --- | --- | --- |
| HARD | 2 | 315 | 0.454 |
| HARD | 3 | 353 | 0.599 |
| HARD | 4 | 362 | 0.567 |
| HARD | 5 | 369 | 0.618 |
| HARD | 6 | 362 | 0.633 |
| HARD | 8 | 365 | 0.690 |
| HARD | 10 | 335 | 0.638 |
| MEDIUM | 2 | 192 | 0.531 |
| MEDIUM | 3 | 188 | 0.578 |
| MEDIUM | 4 | 190 | 0.532 |
| MEDIUM | 5 | 195 | 0.608 |
| MEDIUM | 6 | 195 | 0.583 |
| MEDIUM | 8 | 195 | 0.652 |
| MEDIUM | 10 | 186 | 0.633 |
| SOFT | 2 | 103 | 0.494 |
| SOFT | 3 | 93 | 0.620 |
| SOFT | 4 | 93 | 0.599 |
| SOFT | 5 | 95 | 0.654 |
| SOFT | 6 | 98 | 0.517 |
| SOFT | 8 | 98 | 0.541 |
| SOFT | 10 | 100 | 0.648 |

Each point is the median clean-lap time minus that stint's best clean lap, for stints beginning with a pit stop. Point labels show the number of contributing laps for each compound and stint index.

### B3. Descriptive degradation slopes

![eda degradation compound](figures/eda_degradation_compound.png)

| Compound | Stints | Median slope (s/lap) | Q25 | Q75 | IQR |
| --- | --- | --- | --- | --- | --- |
| MEDIUM | 309 | -0.002 | -0.051 | 0.033 | 0.085 |
| HARD | 405 | 0.000 | -0.048 | 0.030 | 0.078 |
| SOFT | 134 | 0.001 | -0.047 | 0.052 | 0.099 |

![eda degradation circuit](figures/eda_degradation_circuit.png)

| Circuit | Stints | Median slope (s/lap) | Q25 | Q75 | IQR |
| --- | --- | --- | --- | --- | --- |
| las_vegas | 28 | -0.109 | -0.155 | -0.052 | 0.103 |
| melbourne | 18 | -0.085 | -0.092 | -0.078 | 0.014 |
| jeddah | 34 | -0.078 | -0.093 | -0.048 | 0.045 |
| baku | 21 | -0.066 | -0.072 | -0.052 | 0.020 |
| lusail | 50 | -0.055 | -0.124 | 0.010 | 0.134 |
| singapore | 41 | -0.048 | -0.060 | -0.001 | 0.059 |
| miami | 37 | -0.036 | -0.052 | -0.021 | 0.032 |
| silverstone | 38 | -0.031 | -0.052 | -0.016 | 0.036 |
| zandvoort | 35 | -0.024 | -0.051 | 0.001 | 0.053 |
| montreal | 36 | -0.007 | -0.046 | 0.004 | 0.050 |
| interlagos | 49 | 0.001 | -0.108 | 0.020 | 0.128 |
| mexico_city | 38 | 0.004 | -0.198 | 0.022 | 0.220 |
| yas_marina_circuit | 54 | 0.005 | -0.011 | 0.033 | 0.043 |
| monte_carlo | 26 | 0.008 | -0.022 | 0.100 | 0.122 |
| hungaroring | 48 | 0.012 | -0.019 | 0.043 | 0.061 |
| austin | 46 | 0.014 | -0.011 | 0.032 | 0.043 |
| catalunya | 56 | 0.015 | -0.015 | 0.041 | 0.056 |
| spielberg | 42 | 0.028 | 0.011 | 0.036 | 0.025 |
| monza | 41 | 0.030 | 0.011 | 0.045 | 0.034 |
| suzuka | 36 | 0.057 | 0.031 | 0.093 | 0.062 |
| sakhir | 46 | 0.058 | 0.027 | 0.100 | 0.074 |
| spa_francorchamps | 28 | 0.073 | 0.025 | 0.199 | 0.174 |

Slopes are ordinary descriptive lap-time trends for 848 stints with at least 10 clean laps. The boxes show observed distributions only and are not predictions of future pace.

### B4. Clean-run lengths and sequence coverage

![eda clean run lengths](figures/eda_clean_run_lengths.png)

Clean runs: 1785. Clean next-lap samples with 5, 8, and 10 immediately preceding clean laps in the same stint: 11,985, 8,875, and 7,173, respectively.

A run of length L contributes max(L-history, 0) next-lap samples for the stated history length. This convention counts a target lap only when all preceding history laps are clean and consecutive.

### B5. Traffic

![eda gap distribution](figures/eda_gap_distribution.png)

![eda traffic residuals](figures/eda_traffic_residuals.png)

| Gap band | n | Median lap-time residual (s) |
| --- | --- | --- |
| <1.0 s | 4499 | 0.005 |
| 1.0-2.0 s | 3989 | -0.020 |
| >2.0 s | 10246 | -0.052 |

Gap values are shown for clean laps with an earlier line crossing available. Residuals compare clean-lap times with the within-stint quadratic curve fitted for stints with at least 8 clean laps, then group as <1.0 s, 1.0-2.0 s, and >2.0 s; these are associations, not causes.

## Part C — 2024 structural comparison

| Season | Rows | Clean laps | Clean-lap share |
| --- | --- | --- | --- |
| 2023 | 24422 | 19466 | 0.797 |
| 2024 | 26606 | 20928 | 0.787 |

The comparison uses canonical row counts, clean-lap counts, and their share only; it does not calculate 2024 pace or target distributions.

Event funnel counts (structural categories):

| Funnel stage | 2023 | 2024 |
| --- | --- | --- |
| Candidates | 962 | 865 |
| Verified | 833 | 775 |
| Eligible | 433 | 495 |
| Evaluable | 391 | 467 |

First `clean_fail_reason` counts:

| First-failure reason | 2023 | 2024 |
| --- | --- | --- |
| clean | 19466 | 20928 |
| deleted_lap | 376 | 304 |
| fastf1_generated | 7 | 0 |
| inaccurate_timing | 914 | 959 |
| lap_1 | 430 | 465 |
| missing_or_nonpositive_lap_time | 36 | 32 |
| non_dry_or_unknown_compound | 290 | 671 |
| non_green_track_status | 727 | 537 |
| pit_in_lap | 893 | 804 |
| pit_out_lap | 858 | 786 |
| wet_weather | 425 | 1120 |

Canonical-column missing-value rates (%):

| Column | 2023 | 2024 |
| --- | --- | --- |
| air_temp_asof | 0.00 | 0.00 |
| air_temperature | 0.00 | 0.00 |
| circuit_id | 0.00 | 0.00 |
| clean_fail_reason | 0.00 | 0.00 |
| driver_code | 0.00 | 0.00 |
| driver_id | 0.00 | 0.00 |
| driver_number | 0.00 | 0.00 |
| fresh_tyre | 0.00 | 0.00 |
| gap_ahead_on_track_s | 0.12 | 0.14 |
| has_red | 0.00 | 0.00 |
| has_sc_or_vsc | 0.00 | 0.00 |
| has_yellow | 0.00 | 0.00 |
| humidity | 0.00 | 0.00 |
| humidity_asof | 0.00 | 0.00 |
| is_clean_racing_lap | 0.00 | 0.00 |
| is_fastf1_generated | 0.00 | 0.00 |
| is_personal_best | 0.13 | 0.06 |
| is_pit_in_lap | 0.00 | 0.00 |
| is_pit_out_lap | 0.00 | 0.00 |
| lap_deleted | 0.00 | 0.00 |
| lap_deleted_reason | 98.39 | 98.77 |
| lap_end_time | 0.00 | 0.00 |
| lap_number | 0.00 | 0.00 |
| lap_start_time | 0.00 | 0.00 |
| lap_start_utc | 0.00 | 0.00 |
| lap_time_seconds | 0.15 | 0.12 |
| pit_in_time | 96.14 | 96.81 |
| pit_out_time | 96.19 | 96.84 |
| position | 0.14 | 0.11 |
| pressure | 0.00 | 0.00 |
| race_id | 0.00 | 0.00 |
| race_name | 0.00 | 0.00 |
| rainfall | 0.00 | 0.00 |
| rainfall_asof | 0.00 | 0.00 |
| rainfall_source | 0.00 | 0.00 |
| season | 0.00 | 0.00 |
| sector_1_seconds | 2.19 | 2.03 |
| sector_1_session_time | 2.38 | 2.25 |
| sector_2_seconds | 0.17 | 0.12 |
| sector_2_session_time | 0.17 | 0.12 |
| sector_3_seconds | 0.44 | 0.20 |
| sector_3_session_time | 0.44 | 0.20 |
| source_file | 0.00 | 0.00 |
| source_format | 0.00 | 0.00 |
| stint_lap_index | 0.00 | 0.00 |
| stint_number | 0.00 | 0.00 |
| team | 0.00 | 0.00 |
| timing_is_accurate | 0.00 | 0.00 |
| track_status | 0.00 | 0.00 |
| track_status_raw | 0.00 | 0.00 |
| track_temp_asof | 0.00 | 0.00 |
| track_temperature | 0.00 | 0.00 |
| tyre_age_laps | 0.14 | 0.00 |
| tyre_compound | 0.14 | 0.00 |
| weather_sample_time | 0.00 | 0.00 |
| wind_direction | 0.00 | 0.00 |
| wind_speed | 0.00 | 0.00 |

For 2024, only structural categories and nullness were summarized; no 2024 target values, lap-time distributions, or pace plots were produced.

## Open questions for modelling

- Which baseline should the student compare first against a sequence model?
- Which pre-cutoff inputs remain useful after controlling for race context?
- How should tyre age be represented across compounds and stint stages?
- Do traffic associations persist when grouped by circuit and race phase?
- Which clean-history window length offers a useful coverage-versus-context trade-off?
