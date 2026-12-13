# REBOUND Phase 04R - Rule Audit

Audits cover 2023 and 2024 only. 2025 target outcomes and all 2026 holdout data were not inspected.

## 1. Unverified tyre changes

RCM messages from the normalized `rcm.json` tables were matched within the same race and pit-lap neighborhood (pit-in minus one through out-lap plus one), using the car number where present; global red-flag messages in that neighborhood were also considered. Categories are classified by matching drive-through, stop-go, or red-flag text; remaining cases are other.

| Season | Drive-through penalty | Stop-go penalty | Red-flag pit entry | Other | Total unverified |
|---:|---:|---:|---:|---:|---:|
| 2023 | 0 | 0 | 56 | 22 | 78 |
| 2024 | 1 | 3 | 9 | 36 | 49 |

### Other unverified cases

#### 2023

| Race | Pit-in lap | Driver | Event |
|---|---:|---|---|
| 2023_austrian_grand_prix | 2 | ALB | `2023_austrian_grand_prix_ALB_pit_2_3` |
| 2023_austrian_grand_prix | 2 | ALO | `2023_austrian_grand_prix_ALO_pit_2_3` |
| 2023_austrian_grand_prix | 2 | BOT | `2023_austrian_grand_prix_BOT_pit_2_3` |
| 2023_austrian_grand_prix | 2 | DEV | `2023_austrian_grand_prix_DEV_pit_2_3` |
| 2023_austrian_grand_prix | 2 | GAS | `2023_austrian_grand_prix_GAS_pit_2_3` |
| 2023_austrian_grand_prix | 2 | HAM | `2023_austrian_grand_prix_HAM_pit_2_3` |
| 2023_austrian_grand_prix | 2 | HUL | `2023_austrian_grand_prix_HUL_pit_2_3` |
| 2023_austrian_grand_prix | 2 | LEC | `2023_austrian_grand_prix_LEC_pit_2_3` |
| 2023_austrian_grand_prix | 2 | NOR | `2023_austrian_grand_prix_NOR_pit_2_3` |
| 2023_austrian_grand_prix | 2 | OCO | `2023_austrian_grand_prix_OCO_pit_2_3` |
| 2023_austrian_grand_prix | 2 | PER | `2023_austrian_grand_prix_PER_pit_2_3` |
| 2023_austrian_grand_prix | 2 | PIA | `2023_austrian_grand_prix_PIA_pit_2_3` |
| 2023_austrian_grand_prix | 2 | RUS | `2023_austrian_grand_prix_RUS_pit_2_3` |
| 2023_austrian_grand_prix | 2 | SAI | `2023_austrian_grand_prix_SAI_pit_2_3` |
| 2023_austrian_grand_prix | 2 | SAR | `2023_austrian_grand_prix_SAR_pit_2_3` |
| 2023_austrian_grand_prix | 2 | STR | `2023_austrian_grand_prix_STR_pit_2_3` |
| 2023_austrian_grand_prix | 2 | TSU | `2023_austrian_grand_prix_TSU_pit_2_3` |
| 2023_austrian_grand_prix | 2 | VER | `2023_austrian_grand_prix_VER_pit_2_3` |
| 2023_austrian_grand_prix | 2 | ZHO | `2023_austrian_grand_prix_ZHO_pit_2_3` |
| 2023_bahrain_grand_prix | 15 | OCO | `2023_bahrain_grand_prix_OCO_pit_15_16` |
| 2023_british_grand_prix | 36 | ZHO | `2023_british_grand_prix_ZHO_pit_36_37` |
| 2023_japanese_grand_prix | 2 | SAR | `2023_japanese_grand_prix_SAR_pit_2_3` |

#### 2024

| Race | Pit-in lap | Driver | Event |
|---|---:|---|---|
| 2024_abu_dhabi_grand_prix | 24 | LAW | `2024_abu_dhabi_grand_prix_LAW_pit_24_25` |
| 2024_japanese_grand_prix | 11 | ZHO | `2024_japanese_grand_prix_ZHO_pit_11_12` |
| 2024_las_vegas_grand_prix | 11 | OCO | `2024_las_vegas_grand_prix_OCO_pit_11_12` |
| 2024_miami_grand_prix | 31 | MAG | `2024_miami_grand_prix_MAG_pit_31_32` |
| 2024_qatar_grand_prix | 36 | ALB | `2024_qatar_grand_prix_ALB_pit_36_37` |
| 2024_qatar_grand_prix | 37 | ALB | `2024_qatar_grand_prix_ALB_pit_37_38` |
| 2024_qatar_grand_prix | 37 | ALO | `2024_qatar_grand_prix_ALO_pit_37_38` |
| 2024_qatar_grand_prix | 36 | BOT | `2024_qatar_grand_prix_BOT_pit_36_37` |
| 2024_qatar_grand_prix | 36 | GAS | `2024_qatar_grand_prix_GAS_pit_36_37` |
| 2024_qatar_grand_prix | 37 | GAS | `2024_qatar_grand_prix_GAS_pit_37_38` |
| 2024_qatar_grand_prix | 35 | HAM | `2024_qatar_grand_prix_HAM_pit_35_36` |
| 2024_qatar_grand_prix | 36 | HAM | `2024_qatar_grand_prix_HAM_pit_36_37` |
| 2024_qatar_grand_prix | 36 | HUL | `2024_qatar_grand_prix_HUL_pit_36_37` |
| 2024_qatar_grand_prix | 37 | HUL | `2024_qatar_grand_prix_HUL_pit_37_38` |
| 2024_qatar_grand_prix | 36 | LAW | `2024_qatar_grand_prix_LAW_pit_36_37` |
| 2024_qatar_grand_prix | 37 | LAW | `2024_qatar_grand_prix_LAW_pit_37_38` |
| 2024_qatar_grand_prix | 36 | LEC | `2024_qatar_grand_prix_LEC_pit_36_37` |
| 2024_qatar_grand_prix | 37 | LEC | `2024_qatar_grand_prix_LEC_pit_37_38` |
| 2024_qatar_grand_prix | 36 | MAG | `2024_qatar_grand_prix_MAG_pit_36_37` |
| 2024_qatar_grand_prix | 37 | MAG | `2024_qatar_grand_prix_MAG_pit_37_38` |
| 2024_qatar_grand_prix | 36 | NOR | `2024_qatar_grand_prix_NOR_pit_36_37` |
| 2024_qatar_grand_prix | 37 | NOR | `2024_qatar_grand_prix_NOR_pit_37_38` |
| 2024_qatar_grand_prix | 36 | PER | `2024_qatar_grand_prix_PER_pit_36_37` |
| 2024_qatar_grand_prix | 37 | PER | `2024_qatar_grand_prix_PER_pit_37_38` |
| 2024_qatar_grand_prix | 36 | PIA | `2024_qatar_grand_prix_PIA_pit_36_37` |
| 2024_qatar_grand_prix | 37 | PIA | `2024_qatar_grand_prix_PIA_pit_37_38` |
| 2024_qatar_grand_prix | 36 | RUS | `2024_qatar_grand_prix_RUS_pit_36_37` |
| 2024_qatar_grand_prix | 37 | RUS | `2024_qatar_grand_prix_RUS_pit_37_38` |
| 2024_qatar_grand_prix | 36 | SAI | `2024_qatar_grand_prix_SAI_pit_36_37` |
| 2024_qatar_grand_prix | 37 | SAI | `2024_qatar_grand_prix_SAI_pit_37_38` |
| 2024_qatar_grand_prix | 36 | TSU | `2024_qatar_grand_prix_TSU_pit_36_37` |
| 2024_qatar_grand_prix | 37 | TSU | `2024_qatar_grand_prix_TSU_pit_37_38` |
| 2024_qatar_grand_prix | 36 | VER | `2024_qatar_grand_prix_VER_pit_36_37` |
| 2024_qatar_grand_prix | 37 | VER | `2024_qatar_grand_prix_VER_pit_37_38` |
| 2024_qatar_grand_prix | 36 | ZHO | `2024_qatar_grand_prix_ZHO_pit_36_37` |
| 2024_qatar_grand_prix | 37 | ZHO | `2024_qatar_grand_prix_ZHO_pit_37_38` |

## 2. Yellow-flag strictness

Counted rejected pre-cutoff events whose five-lap window had exactly one lap containing code 2, no SC/VSC or red codes, all other laps exactly status `1`, and no other pre-cutoff disqualifying issue. The three pre-pit laps were separately checked for timing, stint, pit, compound, and rainfall validity.

| Season | Rejected only by a single yellow-code lap |
|---:|---:|
| 2023 | 41 |
| 2024 | 30 |

### Yellow-lap position

| Season | Pre-lap 1 | Pre-lap 2 | Pre-lap 3 | Pit-in lap | Out-lap | Total |
|---:|---:|---:|---:|---:|---:|---:|
| 2023 | 12 | 9 | 6 | 5 | 9 | 41 |
| 2024 | 4 | 9 | 4 | 6 | 7 | 30 |

Under the 04R.1 rule, only yellow-only events on the pit-in or out-lap become eligible. SC/VSC and red status anywhere in the window, and yellow on any pre-pit lap, remain disqualifying.

## 3. Weather timing disagreements

The pre-cutoff result compares old pre-joined rainfall vs. `rainfall_asof` over the five laps (three pre, pit-in, out-lap). The future result compares the two post-out-lap target-window laps. Distinct event counts are the union of events with a changed wet/dry result in either window; an additional column counts any per-lap rainfall value difference.

| Season | Pre-cutoff wet/dry changed | Future-window wet/dry changed | Distinct events with either decision changed | Events with any per-lap rainfall mismatch |
|---:|---:|---:|---:|---:|
| 2023 | 13 | 10 | 23 | 95 |
| 2024 | 1 | 13 | 14 | 31 |

## 4. Phase 04R.1 eligibility changes

Only events previously rejected due to a yellow-only pit-in or out-lap status were added. There were no eligible-to-rejected transitions.

| Season | Post-04R eligible / evaluable | Post-04R.1 eligible / evaluable | Rejected to eligible | Eligible to rejected |
|---:|---:|---:|---:|---:|
| 2023 | 419 / 380 | 433 / 391 | 14 | 0 |
| 2024 | 482 / 455 | 495 / 467 | 13 | 0 |

Changed 2023 event IDs:

- `2023_austrian_grand_prix_DEV_pit_12_13`
- `2023_azerbaijan_grand_prix_RUS_pit_49_50`
- `2023_canadian_grand_prix_GAS_pit_33_34`
- `2023_canadian_grand_prix_MAG_pit_35_36`
- `2023_canadian_grand_prix_NOR_pit_35_36`
- `2023_canadian_grand_prix_STR_pit_27_28`
- `2023_las_vegas_grand_prix_OCO_pit_20_21`
- `2023_qatar_grand_prix_ALB_pit_31_32`
- `2023_qatar_grand_prix_BOT_pit_39_40`
- `2023_qatar_grand_prix_HUL_pit_39_40`
- `2023_qatar_grand_prix_LAW_pit_39_40`
- `2023_qatar_grand_prix_MAG_pit_39_40`
- `2023_qatar_grand_prix_RUS_pit_32_33`
- `2023_qatar_grand_prix_TSU_pit_40_41`

Changed 2024 event IDs:

- `2024_abu_dhabi_grand_prix_MAG_pit_55_56`
- `2024_abu_dhabi_grand_prix_VER_pit_29_30`
- `2024_azerbaijan_grand_prix_ZHO_pit_34_35`
- `2024_bahrain_grand_prix_OCO_pit_10_11`
- `2024_bahrain_grand_prix_SAR_pit_10_11`
- `2024_bahrain_grand_prix_STR_pit_9_10`
- `2024_bahrain_grand_prix_ZHO_pit_9_10`
- `2024_belgian_grand_prix_NOR_pit_15_16`
- `2024_belgian_grand_prix_TSU_pit_15_16`
- `2024_japanese_grand_prix_SAR_pit_41_42`
- `2024_monaco_grand_prix_HAM_pit_51_52`
- `2024_monaco_grand_prix_VER_pit_52_53`
- `2024_united_states_grand_prix_RUS_pit_40_41`

The 2025 event output was regenerated structurally; no 2025 target counts or statistics were reported or inspected.
