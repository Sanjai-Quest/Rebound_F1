# REBOUND Phase 04R — Lap Data Quality Report

Canonical lap rows retain every normalized input row. No 2026 holdout data was read.

## Weather clock and row coverage

`weather_time_seconds` is session-relative seconds from source `wT`; lap `lap_end_time` is session-relative `sesT`.
The separate weather table was backward-as-of joined on those clocks (`weather_time_seconds <= lap_end_time`).
For 2025, `weather_utc` is unavailable, but session-relative weather time is present and was used; no pre-joined fallback was needed.

| Season | Median age (s) | 95th percentile (s) | Maximum (s) | Laps older than 180 s | No earlier sample | Cross-race matches |
|---:|---:|---:|---:|---:|---:|---:|
| 2023 | 30.170 | 57.146 | 249.105 | 9 | 0 | 0 |
| 2024 | 30.181 | 57.134 | 60.041 | 0 | 0 | 0 |
| 2025 | 30.012 | 57.070 | 60.011 | 0 | 0 | 0 |

| Season | Rows in | Rows out | Clean racing laps | Clean laps with 5 immediately preceding clean laps in same stint |
|---:|---:|---:|---:|---:|
| 2023 | 24422 | 24422 | 19466 | 11985 |
| 2024 | 26606 | 26606 | 20928 | 13961 |
| 2025 | 26692 | 26692 | 20848 | not reported (reserved) |

## Rainfall source counts

| Season | asof_weather | prejoined_lap | unknown |
|---:|---:|---:|---:|
| 2023 | 24422 | 0 | 0 |
| 2024 | 26606 | 0 | 0 |
| 2025 | 26692 | 0 | 0 |

## Clean-failure counts

### 2023

| First failure (or clean) | Rows |
|---|---:|
| clean | 19466 |
| deleted_lap | 376 |
| fastf1_generated | 7 |
| inaccurate_timing | 914 |
| lap_1 | 430 |
| missing_or_nonpositive_lap_time | 36 |
| non_dry_or_unknown_compound | 290 |
| non_green_track_status | 727 |
| pit_in_lap | 893 |
| pit_out_lap | 858 |
| wet_weather | 425 |

### 2024

| First failure (or clean) | Rows |
|---|---:|
| clean | 20928 |
| deleted_lap | 304 |
| inaccurate_timing | 959 |
| lap_1 | 465 |
| missing_or_nonpositive_lap_time | 32 |
| non_dry_or_unknown_compound | 671 |
| non_green_track_status | 537 |
| pit_in_lap | 804 |
| pit_out_lap | 786 |
| wet_weather | 1120 |

### 2025

| First failure (or clean) | Rows |
|---|---:|
| clean | 20848 |
| deleted_lap | 288 |
| inaccurate_timing | 1577 |
| lap_1 | 465 |
| missing_or_nonpositive_lap_time | 35 |
| non_dry_or_unknown_compound | 1186 |
| non_green_track_status | 518 |
| pit_in_lap | 825 |
| pit_out_lap | 742 |
| wet_weather | 208 |

## Independent rule-failure counts (non-exclusive)

Each rule is counted across all laps independently; a lap may fail multiple rules.

| Rule | 2023 | 2024 | 2025 |
|---|---:|---:|---:|
| missing_or_nonpositive_lap_time | 36 | 32 | 35 |
| lap_1 | 438 | 478 | 479 |
| pit_in_lap | 943 | 849 | 841 |
| pit_out_lap | 930 | 840 | 863 |
| deleted_lap | 394 | 326 | 299 |
| fastf1_generated | 40 | 28 | 33 |
| inaccurate_timing | 3139 | 3049 | 3649 |
| non_green_track_status | 2410 | 2010 | 2835 |
| rainfall_unknown | 0 | 0 | 0 |
| wet_weather | 700 | 1581 | 412 |
| non_dry_or_unknown_compound | 807 | 2215 | 2100 |

## Missing-value percentages by column

### 2023

| Column | Missing |
|---|---:|
| `season` | 0.00% |
| `race_id` | 0.00% |
| `race_name` | 0.00% |
| `circuit_id` | 0.00% |
| `driver_id` | 0.00% |
| `driver_code` | 0.00% |
| `team` | 0.00% |
| `lap_number` | 0.00% |
| `lap_time_seconds` | 0.15% |
| `sector_1_seconds` | 2.19% |
| `sector_2_seconds` | 0.17% |
| `sector_3_seconds` | 0.44% |
| `stint_number` | 0.00% |
| `tyre_compound` | 0.14% |
| `tyre_age_laps` | 0.14% |
| `fresh_tyre` | 0.00% |
| `pit_in_time` | 96.14% |
| `pit_out_time` | 96.19% |
| `lap_start_time` | 0.00% |
| `lap_end_time` | 0.00% |
| `track_status` | 0.00% |
| `timing_is_accurate` | 0.00% |
| `track_temperature` | 0.00% |
| `air_temperature` | 0.00% |
| `humidity` | 0.00% |
| `rainfall` | 0.00% |
| `wind_speed` | 0.00% |
| `wind_direction` | 0.00% |
| `pressure` | 0.00% |
| `driver_number` | 0.00% |
| `lap_start_utc` | 0.00% |
| `weather_sample_time` | 0.00% |
| `sector_1_session_time` | 2.38% |
| `sector_2_session_time` | 0.17% |
| `sector_3_session_time` | 0.44% |
| `position` | 0.14% |
| `is_personal_best` | 0.13% |
| `lap_deleted` | 0.00% |
| `lap_deleted_reason` | 98.39% |
| `is_fastf1_generated` | 0.00% |
| `source_format` | 0.00% |
| `source_file` | 0.00% |
| `is_pit_in_lap` | 0.00% |
| `is_pit_out_lap` | 0.00% |
| `stint_lap_index` | 0.00% |
| `track_status_raw` | 0.00% |
| `has_sc_or_vsc` | 0.00% |
| `has_yellow` | 0.00% |
| `has_red` | 0.00% |
| `rainfall_asof` | 0.00% |
| `track_temp_asof` | 0.00% |
| `air_temp_asof` | 0.00% |
| `humidity_asof` | 0.00% |
| `rainfall_source` | 0.00% |
| `gap_ahead_on_track_s` | 0.12% |
| `clean_fail_reason` | 0.00% |
| `is_clean_racing_lap` | 0.00% |

### 2024

| Column | Missing |
|---|---:|
| `season` | 0.00% |
| `race_id` | 0.00% |
| `race_name` | 0.00% |
| `circuit_id` | 0.00% |
| `driver_id` | 0.00% |
| `driver_code` | 0.00% |
| `team` | 0.00% |
| `lap_number` | 0.00% |
| `lap_time_seconds` | 0.12% |
| `sector_1_seconds` | 2.03% |
| `sector_2_seconds` | 0.12% |
| `sector_3_seconds` | 0.20% |
| `stint_number` | 0.00% |
| `tyre_compound` | 0.00% |
| `tyre_age_laps` | 0.00% |
| `fresh_tyre` | 0.00% |
| `pit_in_time` | 96.81% |
| `pit_out_time` | 96.84% |
| `lap_start_time` | 0.00% |
| `lap_end_time` | 0.00% |
| `track_status` | 0.00% |
| `timing_is_accurate` | 0.00% |
| `track_temperature` | 0.00% |
| `air_temperature` | 0.00% |
| `humidity` | 0.00% |
| `rainfall` | 0.00% |
| `wind_speed` | 0.00% |
| `wind_direction` | 0.00% |
| `pressure` | 0.00% |
| `driver_number` | 0.00% |
| `lap_start_utc` | 0.00% |
| `weather_sample_time` | 0.00% |
| `sector_1_session_time` | 2.25% |
| `sector_2_session_time` | 0.12% |
| `sector_3_session_time` | 0.20% |
| `position` | 0.11% |
| `is_personal_best` | 0.06% |
| `lap_deleted` | 0.00% |
| `lap_deleted_reason` | 98.77% |
| `is_fastf1_generated` | 0.00% |
| `source_format` | 0.00% |
| `source_file` | 0.00% |
| `is_pit_in_lap` | 0.00% |
| `is_pit_out_lap` | 0.00% |
| `stint_lap_index` | 0.00% |
| `track_status_raw` | 0.00% |
| `has_sc_or_vsc` | 0.00% |
| `has_yellow` | 0.00% |
| `has_red` | 0.00% |
| `rainfall_asof` | 0.00% |
| `track_temp_asof` | 0.00% |
| `air_temp_asof` | 0.00% |
| `humidity_asof` | 0.00% |
| `rainfall_source` | 0.00% |
| `gap_ahead_on_track_s` | 0.14% |
| `clean_fail_reason` | 0.00% |
| `is_clean_racing_lap` | 0.00% |

### 2025

| Column | Missing |
|---|---:|
| `season` | 0.00% |
| `race_id` | 0.00% |
| `race_name` | 0.00% |
| `circuit_id` | 0.00% |
| `driver_id` | 0.00% |
| `driver_code` | 0.00% |
| `team` | 0.00% |
| `lap_number` | 0.00% |
| `lap_time_seconds` | 0.13% |
| `sector_1_seconds` | 1.94% |
| `sector_2_seconds` | 0.20% |
| `sector_3_seconds` | 0.21% |
| `stint_number` | 1.67% |
| `tyre_compound` | 1.88% |
| `tyre_age_laps` | 1.97% |
| `fresh_tyre` | 0.00% |
| `pit_in_time` | 96.85% |
| `pit_out_time` | 96.77% |
| `lap_start_time` | 0.00% |
| `lap_end_time` | 0.00% |
| `track_status` | 0.00% |
| `timing_is_accurate` | 0.00% |
| `track_temperature` | 0.00% |
| `air_temperature` | 0.00% |
| `humidity` | 0.00% |
| `rainfall` | 0.00% |
| `wind_speed` | 0.00% |
| `wind_direction` | 0.00% |
| `pressure` | 0.00% |
| `driver_number` | 0.00% |
| `lap_start_utc` | 0.00% |
| `weather_sample_time` | 0.00% |
| `sector_1_session_time` | 2.16% |
| `sector_2_session_time` | 0.20% |
| `sector_3_session_time` | 0.21% |
| `position` | 0.12% |
| `is_personal_best` | 0.07% |
| `lap_deleted` | 0.00% |
| `lap_deleted_reason` | 98.88% |
| `is_fastf1_generated` | 0.00% |
| `source_format` | 0.00% |
| `source_file` | 0.00% |
| `is_pit_in_lap` | 0.00% |
| `is_pit_out_lap` | 0.00% |
| `stint_lap_index` | 0.00% |
| `track_status_raw` | 0.00% |
| `has_sc_or_vsc` | 0.00% |
| `has_yellow` | 0.00% |
| `has_red` | 0.00% |
| `rainfall_asof` | 0.00% |
| `track_temp_asof` | 0.00% |
| `air_temp_asof` | 0.00% |
| `humidity_asof` | 0.00% |
| `rainfall_source` | 0.00% |
| `gap_ahead_on_track_s` | 0.14% |
| `clean_fail_reason` | 0.00% |
| `is_clean_racing_lap` | 0.00% |

## Scheduled race distance source

- 2023: 22 race distances verified from read-only `session_info.json` `total_laps` metadata.
- 2024: 24 race distances verified from read-only `session_info.json` `total_laps` metadata.
- 2025 scheduled distances are unverified because no verifiable `session_info.json` `total_laps` metadata was present; race-progress features are excluded from the feature set.
