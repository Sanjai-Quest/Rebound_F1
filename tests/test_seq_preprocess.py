import numpy as np

from src.models.seq_preprocess import SequencePreprocessor


def test_sequence_preprocessing_is_fit_only():
    step_names = [f"s{i}" for i in range(15)]
    context_names = [f"c{i}" for i in range(10)]
    train_seq = np.ones((20, 5, 15), dtype=float)
    train_ctx = np.ones((20, 10), dtype=float)
    train_seq[:, :, 0] = np.where(
        np.arange(20)[:, None] % 3 == 0,
        np.nan,
        np.arange(20)[:, None],
    )
    preprocessor = SequencePreprocessor(step_names, context_names).fit(train_seq, train_ctx)
    old_step_mean = preprocessor.step_means.copy()
    old_context_mean = preprocessor.context_means.copy()
    eval_seq = train_seq.copy() + 1000
    eval_ctx = train_ctx.copy() + 1000
    eval_seq[:, :, :] = np.nan
    preprocessor.transform(eval_seq, eval_ctx)
    assert np.array_equal(preprocessor.step_means, old_step_mean)
    assert np.array_equal(preprocessor.context_means, old_context_mean)
