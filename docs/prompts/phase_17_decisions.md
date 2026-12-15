# Phase 17 decisions

## D-016: After the backtest, 2025 is for explanation only

**Decision.** From `backtest-2025` on, the committed 2025 predictions file may be read and analysed to explain the results: error breakdowns, prediction spread, model agreement, example stops. No model is retrained, retuned, re-selected, reweighted or added because of anything seen in 2025. The headline model, the frozen weights and the official verdict are final for 2025.

**Why.** 2025 was used once, as a test. If its results feed back into model choices, the 2025 number stops being an honest estimate of performance on unseen data and becomes another tuning score. Explaining a result is fine; acting on it with 2025 as the judge is not.

**What this means for new ideas.** Any improvement suggested by the 2025 analysis (for example, a better sequence model) has to be developed on 2023/2024 and tested on data that hasn't been seen yet, which means 2026.

**Alternatives not chosen.**
- *Allow small fixes on 2025 and re-report:* every fix would quietly turn the test set into a dev set.
- *Don't analyse 2025 at all beyond the official metrics:* safe, but throws away the most useful evidence about why models behaved as they did.

## D-017: The 2026 season stays sealed through Phase 17

**Decision.** The 2026 holdout is not opened, listed or loaded in Phase 17. A 2026 evaluation, if it happens, is a separate Phase 18 with its own pre-registration commit and tag before any 2026 file is touched, using the same frozen `model-v1.1` models and the same scoring code.

**Why.** 2026 is the only remaining unseen season, so it's the only way to test any idea that comes out of the 2025 analysis. It also brings new car, power unit and tyre rules, which makes it a test of how a model trained on 2023–24 copes with a different kind of F1. That's a separate question from "did the model work", and it deserves its own pre-registered phase instead of being mixed into the write-up.

**Alternatives not chosen.**
- *Score 2026 now alongside 2025:* mixes two different questions (same-era generalisation and regulation-change robustness) and removes the last unseen season before any new idea can use it.
- *Never use 2026:* leaves the project without any way to test changes suggested by the 2025 results.

## D-018: The learning curve uses development data only

**Decision.** The Phase 17 learning curve trains Huber ridge, MLP, E2 and RNN V4 on nested, race-level subsets (25/50/75/100%) of the 2023 training races and evaluates on 2024 only. LSTM V4 is left out because of run time. Nothing from the learning curve is saved as a model.

**Why.** The 2025 result raises the question "would the sequence models have done better with more data?" Answering it on 2023 → 2024 keeps 2025 untouched (D-016) and uses the same setup the models were developed under. Sampling whole races avoids leaking information between related stops. Nested subsets make the curve show the effect of adding data, not the luck of which races were drawn.

**Alternatives not chosen.**
- *Learning curve evaluated on 2025:* would make 2025 a development set.
- *Event-level sampling:* stops from the same race would end up split across fractions, which flatters small training sets.
- *Include LSTM V4:* about 2.5 minutes per fit on full data, times seeds and fractions, for a model that performs almost the same as RNN V4. Not worth the run time here.
