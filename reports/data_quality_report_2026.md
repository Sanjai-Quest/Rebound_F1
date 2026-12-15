# REBOUND Phase 04R — Lap Data Quality Report

Canonical lap rows retain every normalized input row. No 2026 holdout data was read.

## Weather clock and row coverage

`weather_time_seconds` is session-relative seconds from source `wT`; lap `lap_end_time` is session-relative `sesT`.
The separate weather table was backward-as-of joined on those clocks (`weather_time_seconds <= lap_end_time`).
For 2025, `weather_utc` is unavailable, but session-relative weather time is present and was used; no pre-joined fallback was needed.

| Season | Median age (s) | 95th percentile (s) | Maximum (s) | Laps older than 180 s | No earlier sample | Cross-race matches |
|---:|---:|---:|---:|---:|---:|---:|
| 2026 | 29.919 | 56.975 | 60.091 | 0 | 0 | 0 |

| Season | Rows in | Rows out | Clean racing laps | Clean laps with 5 immediately preceding clean laps in same stint |
|---:|---:|---:|---:|---:|
| 2026 | 26909 | 26909 | 20752 | not reported (reserved) |

## Rainfall source counts

| Season | asof_weather | prejoined_lap | unknown |
|---:|---:|---:|---:|
| 2026 | 26909 | 0 | 0 |

## Clean-failure counts

### 2026

| First failure (or clean) | Rows |
|---|---:|
| clean | 20752 |
| deleted_lap | 381 |
| inaccurate_timing | 1753 |
| lap_1 | 451 |
| missing_or_nonpositive_lap_time | 179 |
| non_dry_or_unknown_compound | 556 |
| non_green_track_status | 870 |
| pit_in_lap | 952 |
| pit_out_lap | 878 |
| wet_weather | 137 |

## Independent rule-failure counts (non-exclusive)

Each rule is counted across all laps independently; a lap may fail multiple rules.

| Rule | 2023 | 2024 | 2025 |
|---|---:|---:|---:|
| missing_or_nonpositive_lap_time | 0 | 0 | 0 |
| lap_1 | 0 | 0 | 0 |
| pit_in_lap | 0 | 0 | 0 |
| pit_out_lap | 0 | 0 | 0 |
| deleted_lap | 0 | 0 | 0 |
| fastf1_generated | 0 | 0 | 0 |
| inaccurate_timing | 0 | 0 | 0 |
| non_green_track_status | 0 | 0 | 0 |
| rainfall_unknown | 0 | 0 | 0 |
| wet_weather | 0 | 0 | 0 |
| non_dry_or_unknown_compound | 0 | 0 | 0 |

## Missing-value percentages by column

### 2026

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
| `lap_time_seconds` | 0.67% |
| `sector_1_seconds` | 2.50% |
| `sector_2_seconds` | 0.32% |
| `sector_3_seconds` | 0.51% |
| `stint_number` | 0.00% |
| `tyre_compound` | 0.31% |
| `tyre_age_laps` | 1.39% |
| `fresh_tyre` | 0.00% |
| `pit_in_time` | 96.35% |
| `pit_out_time` | 96.47% |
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
| `lap_start_utc` | 0.14% |
| `weather_sample_time` | 0.00% |
| `sector_1_session_time` | 2.72% |
| `sector_2_session_time` | 0.32% |
| `sector_3_session_time` | 0.51% |
| `position` | 0.30% |
| `is_personal_best` | 0.28% |
| `lap_deleted` | 0.14% |
| `lap_deleted_reason` | 98.55% |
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
| `gap_ahead_on_track_s` | 0.10% |
| `clean_fail_reason` | 0.00% |
| `is_clean_racing_lap` | 0.00% |

## Scheduled race distance source

- 2023: 22 race distances verified from read-only `session_info.json` `total_laps` metadata.
- 2024: 24 race distances verified from read-only `session_info.json` `total_laps` metadata.
- 2025 scheduled distances are unverified because no verifiable `session_info.json` `total_laps` metadata was present; race-progress features are excluded from the feature set.
