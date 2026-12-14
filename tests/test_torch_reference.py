import pytest

from src.validation.torch_reference import compare_with_torch


def test_numpy_sequence_models_match_torch_outputs_and_gradients():
    pytest.importorskip("torch")
    differences = compare_with_torch()

    assert {
        "RNN hidden state",
        "RNN output",
        "LSTM hidden state",
        "LSTM cell state",
        "LSTM output",
        "RNN gradient Wx",
        "LSTM gradient b_o",
    }.issubset(differences)
    assert differences
    assert max(differences.values()) < 1e-8
