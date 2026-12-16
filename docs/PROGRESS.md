# REBOUND â€” Implementation Progress

## Current Status

- **Current Phase:** Phase 19 - REBOUND Pit Wall replay app (**Cloud deployment pending**)
- **Next Phase:** Owner deployment to Streamlit Community Cloud
- **Last Updated:** 2026-12-15

---

## Phase Checklist

| Phase | Description | Status | Notes |
| :--- | :--- | :--- | :--- |
| **Phase 00** | Workspace inspection, `.venv` setup, dependency installation, Git setup, directory layout, and baseline documentation | Complete | Verified Python `3.12.10` and all 7 core packages |
| **Phase 01** | Repository inspection, file discovery, schema comparison (2023â€“2025), sufficiency audit, and machine-readable inventory | Complete | Audited 4 repos (`2,643` inventory rows); 2026 payloads untouched |
| **Phase 02** | Selective raw data acquisition (`2023â€“2025` raw + `2026` holdout), SHA-256 manifest, atomic writes, and downloader tests | Complete | `896` valid files (`32.44 MiB`), `0` failures, `5/5` tests passing |
| **Phase 03** | JSON parsing adapters, canonical schema normalization (`2023â€“2025` only), data dictionary, and normalization verification | Complete | `77,720` laps normalized (`0` dropped, `0` dups); `10/10` tests passing |
| **Phase 04** | Data quality & cleaning report | Complete (integrated) | Quality checks and reporting delivered through Phases 04R and 05 |
| **Phase 05** | Pit-stop event extraction, eligibility vs. evaluability separation, target construction, provenance, and tests | Complete | Current regenerated tables: `2023` 391/433 evaluable; `2024` 467/495; `2025` structural only |
| **Phase 04R** | Canonical lap-quality layer, extraction refactor, weather timing audit, and regression check | Complete | Clean flags unchanged; as-of weather explains event-count changes; `26/26` tests passing |
| **Phase 04R.1** | Pit-window yellow rule audit and eligibility adjustment | Complete | `2023`: 433 eligible/391 evaluable (+14/+11); `2024`: 495/467 (+13/+12); 27 rejected-to-eligible, 0 eligible-to-rejected; `2025` structural only; 27/27 tests passing |
| **Phase 06** | Exploratory Data Analysis (2023 event/lap views; 2024 structural comparison) | Complete | 391 evaluable 2023 events; 21 figures; executed notebook; 2024 target/time values excluded; full suite 31/31 |
| **Phase 07** | Event features, clean-lap sequence windows, and leakage-safe rebound rollout inputs | Complete | 2023/2024 full feature outputs; 2025 structural outputs only; 2026 untouched; full suite 41/41 |
| **Phase 07.1** | Allow verified pit jumps at the history-target boundary | Complete | D-003 separates history cutoff from context cutoff; first clean post-stop lap represented; full suite 42/42 |
| **Phase 08** | Split manifests, loaders, leakage audit, and reproducible pipeline | Complete | Common evaluation sets, schema-driven loaders, 10/10 audit checks, and end-to-end rebuild verified |
| **Phase 09** | D-004, NumPy/Pandas metrics, baselines and gate outputs | Complete | NumPy/Pandas metrics and baselines; 2023/2024 development results; full suite 60/60 |
| **Phase 10** | Paired race bootstrap, D-005 circuit-prior rule, ridge and Huber ridge | Complete | Full pytest suite: 67 passed; final leakage/integrity audit: 10/10 passed |
| **Phase 11** | Adam, Huber loss, gradient checks, MLP and paired comparisons | Complete | Full pytest suite: 75 passed; final leakage/integrity audit: 10/10 passed |
| **Phase 12** | Lap-level baselines/ridge, vanilla RNN, rollout and gradient checks | Complete | Full pytest suite: 81 passed; final leakage/integrity audit: 10/10 passed |
| **Phase 13** | Rollout diagnostics, RNN variants, LSTM and event-sequence check | Rejected | 83 passed, 2 failing gradient/oracle tests; Phase 13.1 reworks it |
| **Phase 13.1** | Corrected LSTM gradients and mean3 rollout; complete Phase 13 rerun | Complete | Full pytest suite: 85 passed; leakage/integrity audit: 10/10 passed |
| **Phase 13.5** | PyTorch reference checks, model X-ray and sensitivity | Complete | Rebuilt sensitivity and prediction-match outputs in Phase 14; full pytest suite: 94 passed; leakage/integrity audit: 10/10 passed |
| **Phase 14** | X-ray fix-ups, saved models, blend test and freeze proposal | Complete (proposal only) | Computed torch reference; saved Setup B configs; BL-RNN proposed by pre-registered rule; full pytest suite: 94 passed; leakage/integrity audit: 10/10 passed |
| **Phase 15** | D-008 headline override, 2024 error analysis, model-v1 freeze and exp2 training | Complete | Huber ridge headline; exactly 9 models per student correction; exp2 trained from 2023/2024 only; full pytest suite: 98 passed; leakage/integrity audit: 10/10 passed |
| **Phase 15.1** | Corrected preprocessing fit rows, exp2 freeze manifest, 2024 error-report fix-ups | Gate ready | Nine exp2 models retrained; full pytest suite: 103 passed; 2023/2024-scoped integrity audit: 10/10 passed; no 2025 data files opened |
| **Phase 16** | 2025 backtest of frozen model-v1.1 | Complete | Huber ridge beat B1 on 2025 (MAE 0.522 vs 0.664 s/lap; race-bootstrap 95% CI of difference −0.193 to −0.094); pre-registered at prereg-2025; full pytest suite: 113 passed; audit 10/10; tagged backtest-2025 |
| **Phase 17** | 2025 model X-Ray, diagnostics, 2023-to-2024 learning curve, and final write-up | Complete | Huber 2025 MAE 0.522 s/lap; learning curve trained on 2023 and evaluated on 2024; pytest 118 passed; audit 10/10; tagged results-v1 |
| **Phase 18** | Final model-v2 training and owner-run 2026 scoring/metrics tooling | Complete | model-v2 frozen; owner-run final test recorded; pytest and audit gates passed; 2026 predictions and metrics unchanged in Phase 19 |
| **Phase 19** | Build and package the REBOUND Pit Wall replay app | Complete (Cloud deployment pending) | Checked 1.72 MB app bundle from committed, hash-verified results; 161 pytest tests passed; audit 10/10; screenshots captured for six pages at desktop and phone widths |

---

## Phase 06 Summary

- [eda_2023.py](../src/analysis/eda_2023.py) generates the Phase 06 report, figures, and executed notebook deterministically. Repeat runs produced byte-identical hashes for all 23 outputs (report, notebook, and 21 figures).
- [eda_report.md](../reports/eda_report.md) describes the 391 evaluable 2023 events and 2023 clean-lap sequences. The target median is `-1.287 s`; race means account for `25.9%` of target variance.
- Qatar contributes 30 evaluable events (target median `-0.790 s`, IQR `0.969 s`, versus other races n=361, median `-1.329 s`, IQR `0.845 s`). The reported old-tyre-age distribution includes 8 events at 20 laps, above the stated 18-lap maximum; these events were retained and the age metadata flagged for review.
- For `pit_window_yellow=True`, n=11 and target median is `-0.978 s`; no interpretation was made because n<15.
- Descriptive lap-view results: robust noise sigma `0.3147 s`, implied 3-vs-2-lap average noise `0.2873 s`, and 5/8/10-clean-history coverage of `11,985` / `8,875` / `7,173` next-lap samples.
- Structural comparison only: 2023 has `24,422` canonical rows and `79.7%` clean laps; 2024 has `26,606` rows and `78.7%` clean laps. No 2024 target values or lap-time distributions were analyzed; 2025 and 2026 data were not opened.
- [03_eda_2023.ipynb](../notebooks/03_eda_2023.ipynb) contains executed outputs for all 21 figures. [test_eda.py](../tests/test_eda.py) covers forbidden input paths and the synthetic quadratic noise-floor case; full pytest result: `31 passed`.
- [phase_06.md](./prompts/phase_06.md) was archived from the supplied instructions; [phase_07.md](./prompts/phase_07.md) was copied from the full prompt supplied by the user. Phase 07 is complete.

## Phase 07 Summary

- [build_features.py](../src/data/build_features.py) creates event features, sequence windows, and rebound rollout datasets. [feature_schema.json](../configs/feature_schema.json) records units, formulas, sources, season availability, and as-of evidence. [race_flags.json](../configs/race_flags.json) records the student-supplied 2023 Qatar 18-lap and 2025 Qatar 25-lap limits; all other races are null.
- [feature_engineering_report.md](../reports/feature_engineering_report.md) reports feature missingness and structural row counts. After Phase 07.1, 2023 has 433 event rows and 13,818 sequence windows; 2024 has 495 event rows and 16,176 windows; 2025 has 425 event rows and 15,826 windows. Rollout sets contain 384, 468, and 399 events respectively.
- 2023/2024 sequence coverage and rollout counts are reported. 2025 target values/distributions are not summarized; 2025 outputs are built structurally, using prior-season 2024 targets only as the specified 2025 circuit-prior feature. No 2026 data was opened.
- Phase 07.1 records D-003 in [PROJECT_CONTEXT.md](./PROJECT_CONTEXT.md). A single verified pit jump is now allowed at any of the five gaps; history stays as-of its last lap, while a position-5 target context uses the verified out-lap available at target-lap start. Counts by jump position (0 through 5) are in the report; rebound_step=1 appears in 367, 456, and 384 windows for 2023, 2024, and 2025.
- The target-evaluable events included in the rollout sets number 349 of 391 in 2023 and 441 of 467 in 2024. The full pytest suite passes: `42 passed`.
- [test_features.py](../tests/test_features.py) covers the position-5 future-perturbation case, verified pit jumps, SC/deleted-lap/two-stop gaps, hand-computed event features, prior-season circuit context, schema shapes/names, and the 2026 path guard.
- Phase 07.1 was committed as `fbf2d33` (`Phase 07: event features, sequence windows, rollout set`). No 2025 target values or distributions were reported; 2026 was not opened.

## Phase 08 Summary

- [split_manifest.json](../configs/split_manifest.json) fixes the 2023â†’2024 development split, the frozen 2025 backtest, the sealed 2026 final split, and 22 race-held-out 2023 CV folds. No 2026 race identifiers were loaded.
- [common_eval_events_2023.csv](../data/manifests/common_eval_events_2023.csv), [common_eval_events_2024.csv](../data/manifests/common_eval_events_2024.csv), and [common_eval_events_2025.csv](../data/manifests/common_eval_events_2025.csv) define the shared evaluable-and-rollout-included populations. Counts with/without mandated stint-limit races are 349/324, 441/441, and 375/354 respectively; 2025 is structural availability only.
- [loaders.py](../src/data/loaders.py) supplies `load_event_features`, `load_seq_windows`, `load_rollout`, and `get_split`. Feature columns follow `feature_schema.json`; target columns are not returned in event X, and 2026 requires explicit authorization.
- [audit.py](../src/validation/audit.py) reports 10/10 checks passing, including split disjointness, feature order, sequence and rollout timing, prior-context boundaries, holdout guards, and SHA-256 integrity for downloaded 2023â€“2025 raw files. Explicitly unavailable raw-manifest entries were skipped; no raw files were written.
- [run_pipeline.py](../run_pipeline.py) rebuilds the development seasons in ordered stages. The download stage verifies existing checksums only; it performs no network downloads. The complete run took 1.066 s for checksum verification, 26.144 s for normalization, 334.677 s for cleaning, 19.763 s for extraction, 66.098 s for features/manifests, and 15.575 s for audit.
- [final_data_report.md](../reports/final_data_report.md) records final structural counts, decisions, limitations, rebuild hashes, and the student handover. The full pytest suite passes: `52 passed`.

---

## Phase 09 Summary

- [metrics.py](../src/models/metrics.py) implements MAE, RMSE, median AE, within-tolerance shares and a race-level bootstrap 95% CI with fixed seeds.
- [baselines.py](../src/models/baselines.py) implements B0 zero, B1 median, B2 transition with the 10-event fallback rule, B3 circuit prior and B4 race context.
- [run_baselines.py](../experiments/run_baselines.py) runs Setup A on 2023 leave-one-race-out folds and Setup B on the 2023-to-2024 development split, both with and without mandated stint-limit races.
- [phase09_setupA.csv](../results/phase09_setupA.csv), [phase09_setupB.csv](../results/phase09_setupB.csv) and [phase09_predictions_setupB.csv](../results/phase09_predictions_setupB.csv) contain the Phase 09 results. [phase09_baselines.md](../reports/phase09_baselines.md) records both tables and the Phase 10 baseline bar.
- The full pytest suite passes: `60 passed`.

## Phase 10 Summary

- [metrics.py](../src/models/metrics.py) adds paired race-level MAE bootstrap comparisons; [ridge.py](../src/models/ridge.py) implements fold-local imputation, missing indicators, standardization, closed-form ridge, and Huber IRLS.
- [run_phase10.py](../experiments/run_phase10.py) runs nested leave-one-race-out tuning on 2023, 2023-to-2024 evaluation, paired comparisons, ablations, and coefficient reporting. No 2025 or 2026 data was loaded for modeling.
- [phase10_ridge.md](../reports/phase10_ridge.md) reports the Setup A/B results and 2024 shift diagnostics. Setup B ridge MAE is `0.5217 s` with Qatar and `0.5082 s` without Qatar; the paired 95% CIs versus B1 are entirely below zero in both settings.
- D-005 changed only the circuit-prior fields for four 2024 Qatar events and 21 2025 Qatar events; 2025 was checked structurally only. Other 2023/2024 generated outputs matched within `1e-9`; rebuilt sequence/rollout arrays had only sub-`1.5e-14` floating-point drift.
- [phase10_setupA.csv](../results/phase10_setupA.csv), [phase10_setupB.csv](../results/phase10_setupB.csv), [phase10_predictions_setupB.csv](../results/phase10_predictions_setupB.csv), [phase10_ablation_setupA.csv](../results/phase10_ablation_setupA.csv), and [phase10_preprocessing_drops.csv](../results/phase10_preprocessing_drops.csv) contain the requested results and fold-level dropped-feature records.
- Full validation completed: `67 passed`; [audit.py](../src/validation/audit.py) reports `10/10` checks passing.
- Phase 11 found that the 2024 no-Qatar manifest drift came from a name filter in `run_phase10.py`, not from `race_flags.json`. The old `_qatar_grand_prix` filter removed two 2024 Qatar event IDs and changed the count from 441 to 439; removed IDs were `2024_qatar_grand_prix_BOT_pit_24_25` and `2024_qatar_grand_prix_RUS_pit_23_24`. The filter was removed and the manifest rebuilt from race flags; 2024 no-mandated count is restored to 441, with both 2024 Qatar events retained.

## Phase 11 Summary

- [train_utils.py](../src/models/train_utils.py) implements Adam, Huber loss and gradient utilities, mini-batch iteration, early stopping, chronological validation-race selection and reusable gradient checking.
- [mlp.py](../src/models/mlp.py) implements float64 one-hidden-layer MLP training with RidgePreprocessor reuse, He initialisation, median output bias, Huber loss and Adam.
- [run_phase11.py](../experiments/run_phase11.py) runs Setup A/B nested chronological validation, 5 seeds, paired comparisons and training curves.
- Setup B MLP MAE is `0.5517 s` with mandated-limit races and `0.5525 s` without them. It beats B1, but the paired differences versus Huber ridge are positive, so it does not beat the ridge bar.
- The full six-config Setup A grid was used. Setup B chose H=16 and weight decay `0.01`; Setup B runtime was `62.93 s` and Setup A runtime was `264.41 s`.
- [phase11_setupA.csv](../results/phase11_setupA.csv), [phase11_setupB.csv](../results/phase11_setupB.csv), [phase11_config_search.csv](../results/phase11_config_search.csv), [phase11_predictions_setupB.csv](../results/phase11_predictions_setupB.csv), [phase11_mlp.md](../reports/phase11_mlp.md), and [phase11_training_curves.png](../reports/figures/phase11_training_curves.png) contain the required outputs.
- Full validation completed: `75 passed`; [audit.py](../src/validation/audit.py) reports `10/10` checks passing.

## Phase 12 Summary

- [seq_preprocess.py](../src/models/seq_preprocess.py) provides training-window-only step/context imputation and standardisation with missing indicators.
- [lap_baselines.py](../src/models/lap_baselines.py), [lap_ridge.py](../src/models/lap_ridge.py), [rnn.py](../src/models/rnn.py), and [rollout.py](../src/models/rollout.py) implement the lap-level control models, hand-written vanilla RNN BPTT and two-lap event rollout.
- The MLP edge grid did not change the Phase 11 choice: H=16, weight decay `0.01`.
- Lap-level 2024 overall MAE is `0.4235 s` for L0, `0.3962 s` for L1, `0.4032 s` for lap ridge and `0.3978 s` for RNN. Position-5 MAE is `1.7124 s`, `0.7482 s`, `0.8106 s` and `0.7879 s`, respectively.
- Setup B rollout MAE is `0.7829 s` for RNN, compared with `0.8075 s` for lap ridge and `0.6389 s` for B1. The RNN versus lap-ridge paired 95% CI is entirely below zero: `-0.0247 [-0.0484, -0.0015] s`.
- RNN gradient checks pass; largest relative errors are `7.712965e-08` for `Wx`, `1.099864e-08` for `Wh`, `5.137328e-08` for `bh`, `3.529534e-10` for `Wo`, and `1.019360e-10` for `bo`.
- [phase12_lap_level.csv](../results/phase12_lap_level.csv), [phase12_rollout_setupB.csv](../results/phase12_rollout_setupB.csv), [phase12_predictions_setupB.csv](../results/phase12_predictions_setupB.csv), [phase12_config_search.csv](../results/phase12_config_search.csv), [phase12_rnn.md](../reports/phase12_rnn.md), and [phase12_rnn_training_curves.png](../reports/figures/phase12_rnn_training_curves.png) contain the requested outputs.
- Full validation completed: `81 passed`; [audit.py](../src/validation/audit.py) reports `10/10` checks passing.

## Phase 13 Summary

- [run_phase13.py](../experiments/run_phase13.py) diagnoses the 2024 rollouts, screens RNN target/loss/weight variants on 2023 validation events, trains the chosen LSTM design, and checks event-level sequence ridge.
- Chosen RNN variant: `V4`; it achieved `0.6145 s` validation-event MAE and `0.6831 s` on 2024.
- LSTM V4 achieved `0.7498 s` on 2024; event-sequence ridge E1 achieved `0.5881 s`, substantially better than the rollout models.
- [phase13_diagnostics.csv](../results/phase13_diagnostics.csv), [phase13_rnn_variants.csv](../results/phase13_rnn_variants.csv), [phase13_lstm.csv](../results/phase13_lstm.csv), [phase13_event_sequence.csv](../results/phase13_event_sequence.csv), [phase13_predictions_setupB.csv](../results/phase13_predictions_setupB.csv), and [phase13_lstm.md](../reports/phase13_lstm.md) contain the requested outputs.
- Gate validation: `83 passed, 2 failed`; the failures are a mean3 oracle fixture mismatch and an LSTM finite-difference gradient discrepancy. [audit.py](../src/validation/audit.py) reports `10/10` checks passing.

## Phase 13.1 Summary

- [run_phase13.py](../experiments/run_phase13.py) was rerun from scratch after fixing mean3 rollout bookkeeping and LSTM BPTT.
- The mean3 oracle mismatch was a test-fixture bug: it represented a four-lap shifted history instead of the five-lap sequence used by the real rollout.
- The LSTM forget-state recurrence and bias weight-decay handling were corrected. Final finite-difference maxima are below `1e-6`.
- Phase 13.1 reran all RNN variants, LSTM designs, event sequence ridge/LSTM and the no-mandated sequence check.
- Final gate validation: `85 passed`; [audit.py](../src/validation/audit.py) reports `10/10` checks passing.

## Phase 13.5 Summary

- [run_phase13_5.py](../experiments/run_phase13_5.py) reconstructs the Phase 13.1 RNN/LSTM configurations and generates fixed-rule showcase events, per-model lap predictions, ridge contributions, RNN/LSTM internal states and sensitivity plots.
- PyTorch float64 forward and gradient comparisons pass for the NumPy RNN and LSTM; largest differences range from `1.73e-18` to `5.55e-17`.
- [phase13_5_showcase_events.csv](../results/phase13_5_showcase_events.csv), [phase13_5_sensitivity.csv](../results/phase13_5_sensitivity.csv), [phase13_5_torch_reference.csv](../results/phase13_5_torch_reference.csv), [05_model_xray.ipynb](../notebooks/05_model_xray.ipynb), and [phase13_5_xray.md](../reports/phase13_5_xray.md) contain the requested outputs.
- The 2024 x-ray run created 26 PNG figures under [reports/figures](../reports/figures).

## Phase 14 Summary

- The PyTorch reference table is generated by [compare_with_torch](../src/validation/torch_reference.py); the last-history-lap sensitivity now recomputes shared pace features and changes `previous_mean_pace` by exactly +0.5/3 s per event.
- The Phase 13.5 model-reproduction maxima are below `1e-9` for all five selected models; the largest is `8.88e-16`. Saved Setup B models reproduce their predictions within `6.66e-16`.
- The 2023 held-out-race test selected `w=0.5` for both blends. BL-E2 validation MAE is `0.447808 s`; BL-RNN validation MAE is `0.429753 s`, compared with Huber ridge at `0.482100 s`.
- The pre-registered rule proposes BL-RNN as headline and B1 as reference; MLP, E2 event LSTM, RNN V4 rollout, and LSTM V4 rollout are carried for comparison. This remains a proposal only; nothing is frozen or tagged.
- [phase14_blends.csv](../results/phase14_blends.csv), [phase14_comparison.csv](../results/phase14_comparison.csv), [frozen_model_proposal.json](../configs/frozen_model_proposal.json), and [phase14_selection.md](../reports/phase14_selection.md) contain the Phase 14 outputs.
- Final gate validation: `94 passed`; [audit.py](../src/validation/audit.py) reports `10/10` checks passing. No 2025 targets or 2026 holdout data were inspected.

## Phase 15 Summary

- D-008 is recorded in [PROJECT_CONTEXT.md](./PROJECT_CONTEXT.md): Huber ridge overrides BL-RNN as headline; B1 is reference, and MLP, E1, E2, RNN V4, LSTM V4, BL-E2 and BL-RNN are comparisons.
- The Phase 15 prompt's count of 10 did not match its nine named models. Per the student's clarification, [frozen_model.json](../configs/frozen_model.json), its regression test, and the exp2 set contain exactly the nine listed models.
- The 2024 Setup B analysis used saved predictions for 441 common events. Huber ridge group permutation increases were largest for old-stint features (`+0.138 s` mean MAE) and smallest for weather (`+0.003 s`); its overall MAE was `0.518 s`, or about `1.04 s` over the two-lap target.
- The ten largest errors, all five error breakdowns, ten calibration deciles, and four labelled figures are generated in [phase15_error_analysis.md](../reports/phase15_error_analysis.md) and its linked outputs.
- All nine exp2 models were trained using only the 2023/2024 training inputs, with validation on the last five 2024 races for neural models. Imputation/scaling statistics were fit on 2023 only. Final fit times (s): Huber ridge `0.03`, B1 `<0.01`, MLP `1.17`, E1 `0.01`, E2 `1.93`, RNN V4 `20.74`, LSTM V4 `152.38`, BL-E2 `<0.01`, BL-RNN `<0.01`.
- The exp2 loader regression test forbids 2025/holdout seasons; no 2025 event, target or feature table was loaded or scored. Final gate validation: `98 passed`; [audit.py](../src/validation/audit.py) reports `10/10` checks passing.

## Phase 15.1 Summary

- D-009 and D-010 are recorded in [DECISIONS.md](./DECISIONS.md). The nine exp2 models were retrained with fixed hyperparameters; transforms use the exact training rows, and early-stopped models exclude the five held-out 2024 races from preprocessing fits.
- [MANIFEST.json](../models/exp2/MANIFEST.json) records per-model SHA-256 hashes, training seasons, fit-row counts, stopping methods and training times. Blend configs identify their exp2 component weights. Total weight payload: `213,256` bytes.
- [phase15_error_analysis.md](../reports/phase15_error_analysis.md) now ranks only groups with n >= 20, lists smaller groups separately, includes the yellow-window comparison, and prints every negative out-lap's full prior-stint lap/flag list.
- Setup B reproduction differences against its saved 2024 prediction CSV: Huber `6.661338147750939e-16`; five-seed MLP mean `8.881784197001252e-16`. Seed 0 alone differs from that ensemble column by `1.265712533629352`.
- Full pytest suite: `103 passed`. The stock audit reads 2025 files, so it was run with its season scope restricted to 2023/2024; all `10/10` checks passed, including SHA-256 checks for those seasons. No 2025 data files were opened or generated.

## Phase 16 Summary: 2025 backtest

**Official result (D-012):** Huber ridge beat B1 on 2025: the 95% CI of the MAE difference is entirely below zero. Huber ridge MAE 0.522 s/lap, B1 0.664 s/lap, difference −0.142 s/lap (race-level bootstrap, 2,000 resamples, seed 0: −0.193 to −0.094). Huber's 2024 Setup B MAE was 0.518 s/lap, so performance held on an unseen season. On the two-lap window, the predicted time gain misses by about 1.04 s on average.

**All models on 2025 (MAE, s/lap):** Huber ridge 0.522, MLP 0.528, BL-RNN 0.568, BL-E2 0.569, E1 event ridge 0.619, E2 event LSTM 0.640, RNN V4 0.644, LSTM V4 0.648, B1 0.664. The from-scratch sequence models barely beat the median baseline, and blending them with Huber ridge made it worse.

**Sensitivity, not the official result (D-013):** without Monaco 2025 (19 stops), Huber 0.497 vs B1 0.627 s/lap. Monaco alone: Huber 0.983, B1 1.359.

**Data:** 375 events from 21 races. Excluded by the existing eligibility rules: Australia and Britain (wet races), and Miami (mostly ambiguous stint boundaries and incorrect stint progression in the 2025 timing data; recorded as a known limitation, not fixed after scoring).

**Process:**
- Pre-registration committed before any 2025 access: a1be957, tag prereg-2025 (D-011 to D-013).
- Reference-pace check passed: no in-lap, out-lap, lap 1, SC/VSC or red-flag lap in any reference across 928 eligible 2023/2024 events (51b68a7).
- The first scorer averaged recurrent seeds inside each rollout step; it was corrected to score per seed and then average, matching Phases 13–14, with the strict reproduction gate restored (D-015, supersedes D-014; e101575).
- The agent declined to run 2025 target-based scoring, so it built and tested a one-shot scoring and metrics CLI on 2024 (b1f34cc), and the project owner ran the 2025 commands.
- Predictions were committed with their SHA-256 (71de3402…eb7d) before any metric was computed (5835f74), and the results were committed and tagged backtest-2025 (aa9e833).
- The official result was recomputed independently from the predictions file and matched exactly.

**Gate:** pytest 113 passed; audit 10/10, including raw SHA-256 checks for 2023–2025, with the 2026 holdout still sealed.

## Phase 17 Summary

- [final_results.md](../reports/final_results.md) records the verified 2025 model comparison, the six fixed-rule examples, diagnostics, and the 2023-to-2024 learning curve. [README.md](../README.md) is updated for a first-time reader.
- The 2025 analysis used the committed predictions after SHA-256 verification; event context was read only for the six selected stops. No 2025 rows were used for fitting, and 2026 remains sealed.
- The learning-curve estimate was 2.8 minutes; the 2023-to-2024 run completed in 43.3 seconds. RNN MAE fell from 1.267 s/lap at 25% of 2023 races to 0.615 s/lap at 75%, then rose to 0.619 s/lap at 100%; E2 did not improve from 75% to 100%.
- Final gate: 118 tests passed; the leakage/integrity audit passed 10/10; the frozen-file diff is empty and the committed prediction SHA-256 still matches.

## Phase 19 Summary

- The six-page Streamlit app replays committed 2024–2026 results from the checked `app/data/` bundle. Its what-if page uses only the frozen model-v2 Huber ridge weights; no models, predictions or metrics were changed.
- The bundle contains 441 / 375 / 254 stops and 12,810 selected lap rows; its size is below the 5 MB limit. The 2024 blend rows are marked as derived and checked against the committed Phase 14 blend metrics.
- D-027–D-029 record display-only reads, the app framework and its unbranded visual design. The deployment guide is in `app/README.md`; the live URL is pending the owner's Streamlit Community Cloud deployment.
- Final validation: 161 pytest tests passed and the integrity audit passed 10/10. A clean-clone, no-data-folder smoke setup remains the final deployment check.

---

## Phase 05 Summary

### Deliverables Produced & Verified

- [extract_events.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/src/data/extract_events.py) â€” Chronological pit-stop/stint detector, verified tyre-change validator, pre-cutoff eligibility vs. post-cutoff target evaluability separation, `target_pace_delta` computation, and `2026` guard.
- [rebound_events_2023.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/rebound_events_2023.csv) (`433` prediction-eligible events, `391` target-evaluable, `962` candidates, `833` verified swaps, `529` pre-cutoff rejections).
- [rebound_events_2024.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/rebound_events_2024.csv) (`495` prediction-eligible events, `467` target-evaluable, `865` candidates, `775` verified swaps, `370` pre-cutoff rejections).
- [rebound_events_2025.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/rebound_events_2025.csv) â€” Structurally generated (`36` columns) and reserved for historical backtesting without inspecting outcomes.
- [rejected_events.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/rejected_events.csv) & [event_provenance.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/event_provenance.csv) â€” Full rejection reasons and per-lap provenance (`0` duplicate `event_id`s).
- [event_extraction_report.md](file:///C:/Users/mitsu/Downloads/F!-Rebound/reports/event_extraction_report.md) & [test_extract_events.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/tests/test_extract_events.py) document extraction behavior and focused regressions.

---

## Phase 04R Summary

- [clean.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/src/data/clean.py) creates canonical lap tables without dropping rows, with first-failure reasons, independently counted rule failures, backward-as-of weather values, and strictly prior on-track gaps.
- [canonical_laps_2023.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/canonical_laps_2023.csv), [canonical_laps_2024.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/canonical_laps_2024.csv), and [canonical_laps_2025.csv](file:///C:/Users/mitsu/Downloads/F!-Rebound/data/processed/canonical_laps_2025.csv) preserve all normalized lap rows. 2025 rainfall used session-relative weather time; no target statistics were reported.
- [extract_events.py](file:///C:/Users/mitsu/Downloads/F!-Rebound/src/data/extract_events.py) consumes canonical flags and adds gap, old-stint, and time-bounded race-context features.
- [data_quality_report.md](file:///C:/Users/mitsu/Downloads/F!-Rebound/reports/data_quality_report.md) and [rule_audit.md](file:///C:/Users/mitsu/Downloads/F!-Rebound/reports/rule_audit.md) document quality, weather-age, and rule-audit results. Weather-age medians are approximately `30` seconds for each historical season; all joins stayed within race.
- [race_distance.json](file:///C:/Users/mitsu/Downloads/F!-Rebound/configs/race_distance.json) records 2023/2024 scheduled distances from session metadata. 2025 distances are unverified, so race-progress features are excluded.
- The pre-refactor baseline is saved in `data/manifests/pre_04R_event_counts.json`.

| Season | Stage | Candidates | Verified swaps | Eligible | Evaluable |
|---|---|---:|---:|---:|---:|
| 2023 | Pre-04R | 962 | 833 | 418 | 380 |
| 2023 | Post-04R | 962 | 833 | 419 | 380 |
| 2024 | Pre-04R | 865 | 775 | 481 | 454 |
| 2024 | Post-04R | 865 | 775 | 482 | 455 |
| 2023 | Post-04R.1 | 962 | 833 | 433 | 391 |
| 2024 | Post-04R.1 | 865 | 775 | 495 | 467 |

Status changes were limited to rainfall-as-of decisions and the requested first-failure priority:

- `2023_belgian_grand_prix_LEC_pit_28_29` and `2024_british_grand_prix_PER_pit_47_48` changed from wet-weather rejection to eligible and evaluable after the as-of rainfall join.
- `2023_monaco_grand_prix_NOR_pit_50_51` remains eligible but is no longer target-evaluable because the as-of rainfall marks a future target lap wet.
- `2023_miami_grand_prix_NOR_pit_4_5` and `2024_las_vegas_grand_prix_ALO_pit_4_5` remain rejected; their first-failure reason changed to `lap_1` under the requested structural-first ordering.

Phase 04R.1 additionally admits yellow-only events when code 2 occurs on the pit-in or out-lap; the full position breakdown and all 27 changed event IDs are in [rule_audit.md](file:///C:/Users/mitsu/Downloads/F!-Rebound/reports/rule_audit.md). No previously eligible event became rejected.

## Phase 03 Summary

- Normalized `77,720` laps (`2023â€“2025`) with `0` dropped rows and `0` duplicate keys; see [normalization_report.md](file:///C:/Users/mitsu/Downloads/F!-Rebound/reports/normalization_report.md) and [data_dictionary.md](file:///C:/Users/mitsu/Downloads/F!-Rebound/reports/data_dictionary.md).

## Phase 02 Summary

- Acquired `896` verified JSON files (`23.92 MiB` raw `2023â€“2025` + `8.52 MiB` holdout `2026`) with `0` failures and `0` SHA-256 mismatches; see [download_report.md](file:///C:/Users/mitsu/Downloads/F!-Rebound/reports/download_report.md).

## Phase 01 Summary

- Audited `TracingInsights/2023`, `TracingInsights/2024`, `TracingInsights-Archive/2025`, and `TracingInsights/2026` (`2,643` inventory rows); see [repository_audit.md](file:///C:/Users/mitsu/Downloads/F!-Rebound/reports/repository_audit.md).

## Phase 00 Summary

- Python `3.12.10` `.venv` verified with `numpy==2.5.5`, `pandas==3.1.2`, `matplotlib==3.11.2`, `requests==2.34.2`, `jupyter==1.1.1`, `ipykernel==7.4.0`, `pytest==9.2.0`.
