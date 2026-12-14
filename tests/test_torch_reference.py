import importlib.util

import numpy as np
import pytest

from src.models.rnn import VanillaRNN
from src.models.lstm import LSTM


torch = pytest.importorskip(
    "torch",
    reason="PyTorch is not installed; CPU reference comparison is skipped.",
)
torch.set_default_dtype(torch.float64)


def test_numpy_rnn_matches_torch():
    rng = np.random.default_rng(101)
    X = rng.normal(size=(4, 5, 4))
    ctx = rng.normal(size=(4, 2))
    numpy_model = VanillaRNN(hidden_units=3, seed=101)
    numpy_model._initialise(4, 2, 0.0)
    _, cache = numpy_model.forward(X, ctx, cache=True)
    numpy_hidden = cache[0][-1]
    numpy_output = numpy_model.forward(X, ctx)

    torch_model = torch.nn.RNN(4, 3, batch_first=True, nonlinearity="tanh", dtype=torch.float64)
    with torch.no_grad():
        torch_model.weight_ih_l0.copy_(torch.tensor(numpy_model.parameters["Wx"].T))
        torch_model.weight_hh_l0.copy_(torch.tensor(numpy_model.parameters["Wh"].T))
        torch_model.bias_ih_l0.copy_(torch.tensor(numpy_model.parameters["bh"]))
        torch_model.bias_hh_l0.zero_()
    torch_output, torch_hidden = torch_model(torch.tensor(X, dtype=torch.float64))
    head = torch.nn.Linear(5, 1, dtype=torch.float64)
    with torch.no_grad():
        head.weight.copy_(torch.tensor(numpy_model.parameters["Wo"][None, :]))
        head.bias.copy_(torch.tensor(numpy_model.parameters["bo"]))
    torch_prediction = head(
        torch.cat([torch_hidden[-1], torch.tensor(ctx, dtype=torch.float64)], dim=-1)
    ).reshape(-1)
    torch_hidden_value = torch_hidden[-1].detach().numpy()
    assert np.max(np.abs(numpy_hidden - torch_hidden_value)) < 1e-10
    assert np.max(np.abs(numpy_output - torch_prediction.detach().numpy())) < 1e-10


def test_numpy_lstm_matches_torch():
    rng = np.random.default_rng(102)
    X = rng.normal(size=(3, 5, 4))
    ctx = rng.normal(size=(3, 2))
    numpy_model = LSTM(hidden_units=3, seed=102)
    numpy_model._initialise(4, 2, 0.0)
    numpy_output, states = numpy_model.forward(X, ctx, cache=True)

    torch_model = torch.nn.LSTM(4, 3, batch_first=True, dtype=torch.float64)
    p = numpy_model.parameters
    with torch.no_grad():
        # NumPy gate blocks are input, forget, cell, output; PyTorch uses the same order.
        torch_model.weight_ih_l0.copy_(torch.tensor(np.concatenate([
            p["Wx_i"].T, p["Wx_f"].T, p["Wx_g"].T, p["Wx_o"].T
        ], axis=0)))
        torch_model.weight_hh_l0.copy_(torch.tensor(np.concatenate([
            p["Wh_i"].T, p["Wh_f"].T, p["Wh_g"].T, p["Wh_o"].T
        ], axis=0)))
        torch_model.bias_ih_l0.copy_(torch.tensor(np.concatenate([
            p["b_i"], p["b_f"], p["b_g"], p["b_o"]
        ])))
        torch_model.bias_hh_l0.zero_()
    torch_output, (torch_hidden, torch_cell) = torch_model(torch.tensor(X, dtype=torch.float64))
    torch_head = torch.nn.Linear(5, 1, dtype=torch.float64)
    with torch.no_grad():
        torch_head.weight.copy_(torch.tensor(p["Wo"][None, :]))
        torch_head.bias.copy_(torch.tensor(p["bo"]))
    torch_prediction = torch_head(torch.cat([torch_hidden[-1], torch.tensor(ctx, dtype=torch.float64)], dim=-1)).reshape(-1)
    assert np.max(np.abs(states[-1][1] - torch_hidden[-1].detach().numpy())) < 1e-10
    assert np.max(np.abs(states[-1][2] - torch_cell[-1].detach().numpy())) < 1e-10
    assert np.max(np.abs(numpy_output - torch_prediction.detach().numpy())) < 1e-10


def test_rnn_gradients_match_torch():
    rng = np.random.default_rng(103)
    X = rng.normal(size=(4, 5, 4))
    ctx = rng.normal(size=(4, 2))
    y = rng.normal(size=4)
    numpy_model = VanillaRNN(hidden_units=3, weight_decay=0.01, seed=103)
    numpy_model._initialise(4, 2, 0.0)
    _, numpy_gradients = numpy_model.loss_and_grad(X, ctx, y)

    torch_model = torch.nn.RNN(4, 3, batch_first=True, nonlinearity="tanh", dtype=torch.float64)
    with torch.no_grad():
        torch_model.weight_ih_l0.copy_(torch.tensor(numpy_model.parameters["Wx"].T))
        torch_model.weight_hh_l0.copy_(torch.tensor(numpy_model.parameters["Wh"].T))
        torch_model.bias_ih_l0.copy_(torch.tensor(numpy_model.parameters["bh"]))
        torch_model.bias_hh_l0.zero_()
    head = torch.nn.Linear(5, 1, dtype=torch.float64)
    with torch.no_grad():
        head.weight.copy_(torch.tensor(numpy_model.parameters["Wo"][None, :]))
        head.bias.copy_(torch.tensor(numpy_model.parameters["bo"]))
    tx = torch.tensor(X, dtype=torch.float64, requires_grad=False)
    tc = torch.tensor(ctx, dtype=torch.float64, requires_grad=False)
    ty = torch.tensor(y, dtype=torch.float64)
    _, hidden = torch_model(tx)
    prediction = head(torch.cat([hidden[-1], tc], dim=-1)).reshape(-1)
    residual = prediction - ty
    loss = torch.mean(torch.where(
        residual.abs() <= 0.5,
        0.5 * residual * residual,
        0.5 * residual.abs() - 0.125,
    ))
    loss = loss + 0.005 * (
        torch_model.weight_ih_l0.square().sum()
        + torch_model.weight_hh_l0.square().sum()
        + head.weight.square().sum()
    )
    loss.backward()
    gradients = {
        "Wx": torch_model.weight_ih_l0.grad.detach().numpy().T,
        "Wh": torch_model.weight_hh_l0.grad.detach().numpy().T,
        "bh": torch_model.bias_ih_l0.grad.detach().numpy(),
        "Wo": head.weight.grad.detach().numpy().reshape(-1),
        "bo": head.bias.grad.detach().numpy(),
    }
    assert all(np.max(np.abs(numpy_gradients[name] - gradients[name])) < 1e-8 for name in gradients)


def test_lstm_gradients_match_torch():
    rng = np.random.default_rng(104)
    X = rng.normal(size=(3, 5, 4))
    ctx = rng.normal(size=(3, 2))
    y = rng.normal(size=3)
    numpy_model = LSTM(hidden_units=3, weight_decay=0.01, seed=104)
    numpy_model._initialise(4, 2, 0.0)
    _, numpy_gradients = numpy_model.loss_and_grad(X, ctx, y)

    torch_model = torch.nn.LSTM(4, 3, batch_first=True, dtype=torch.float64)
    p = numpy_model.parameters
    with torch.no_grad():
        torch_model.weight_ih_l0.copy_(torch.tensor(np.concatenate([
            p["Wx_i"].T, p["Wx_f"].T, p["Wx_g"].T, p["Wx_o"].T
        ], axis=0)))
        torch_model.weight_hh_l0.copy_(torch.tensor(np.concatenate([
            p["Wh_i"].T, p["Wh_f"].T, p["Wh_g"].T, p["Wh_o"].T
        ], axis=0)))
        torch_model.bias_ih_l0.copy_(torch.tensor(np.concatenate([
            p["b_i"], p["b_f"], p["b_g"], p["b_o"]
        ])))
        torch_model.bias_hh_l0.zero_()
    head = torch.nn.Linear(5, 1, dtype=torch.float64)
    with torch.no_grad():
        head.weight.copy_(torch.tensor(p["Wo"][None, :]))
        head.bias.copy_(torch.tensor(p["bo"]))
    tx = torch.tensor(X, dtype=torch.float64)
    tc = torch.tensor(ctx, dtype=torch.float64)
    ty = torch.tensor(y, dtype=torch.float64)
    _, (hidden, _) = torch_model(tx)
    prediction = head(torch.cat([hidden[-1], tc], dim=-1)).reshape(-1)
    residual = prediction - ty
    loss = torch.mean(torch.where(
        residual.abs() <= 0.5,
        0.5 * residual * residual,
        0.5 * residual.abs() - 0.125,
    ))
    loss = loss + 0.005 * sum(
        tensor.square().sum()
        for tensor in (
            torch_model.weight_ih_l0,
            torch_model.weight_hh_l0,
            head.weight,
        )
    )
    loss.backward()
    ih = torch_model.weight_ih_l0.grad.detach().numpy()
    hh = torch_model.weight_hh_l0.grad.detach().numpy()
    bih = torch_model.bias_ih_l0.grad.detach().numpy()
    blocks = ["i", "f", "g", "o"]
    comparison = {}
    for offset, gate in enumerate(blocks):
        comparison[f"Wx_{gate}"] = ih[offset * 3:(offset + 1) * 3].T
        comparison[f"Wh_{gate}"] = hh[offset * 3:(offset + 1) * 3].T
        comparison[f"b_{gate}"] = bih[offset * 3:(offset + 1) * 3]
    comparison["Wo"] = head.weight.grad.detach().numpy().reshape(-1)
    comparison["bo"] = head.bias.grad.detach().numpy()
    assert all(np.max(np.abs(numpy_gradients[name] - comparison[name])) < 1e-8 for name in comparison)
