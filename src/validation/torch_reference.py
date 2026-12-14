"""Numerical reference comparisons for the NumPy sequence models."""

from __future__ import annotations

import numpy as np

from src.models.lstm import LSTM
from src.models.rnn import VanillaRNN


def compare_with_torch() -> dict[str, float]:
    """Return maximum float64 differences against CPU PyTorch references."""
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError("PyTorch is required to run the reference comparison.") from exc

    dtype = torch.float64
    differences: dict[str, float] = {}

    def record(name: str, left, right) -> None:
        differences[name] = float(
            np.max(np.abs(np.asarray(left, dtype=float) - np.asarray(right, dtype=float)))
        )

    rng = np.random.default_rng(101)
    X = rng.normal(size=(4, 5, 4))
    ctx = rng.normal(size=(4, 2))
    y = rng.normal(size=4)
    rnn = VanillaRNN(hidden_units=3, weight_decay=0.01, seed=103)
    rnn._initialise(4, 2, 0.0)
    numpy_output, cache = rnn.forward(X, ctx, cache=True)
    numpy_hidden = cache[0][-1]

    torch_rnn = torch.nn.RNN(4, 3, batch_first=True, nonlinearity="tanh", dtype=dtype)
    torch_head = torch.nn.Linear(5, 1, dtype=dtype)
    with torch.no_grad():
        torch_rnn.weight_ih_l0.copy_(torch.tensor(rnn.parameters["Wx"].T))
        torch_rnn.weight_hh_l0.copy_(torch.tensor(rnn.parameters["Wh"].T))
        torch_rnn.bias_ih_l0.copy_(torch.tensor(rnn.parameters["bh"]))
        torch_rnn.bias_hh_l0.zero_()
        torch_head.weight.copy_(torch.tensor(rnn.parameters["Wo"][None, :]))
        torch_head.bias.copy_(torch.tensor(rnn.parameters["bo"]))
    torch_output, torch_hidden = torch_rnn(torch.tensor(X, dtype=dtype))
    torch_prediction = torch_head(
        torch.cat([torch_hidden[-1], torch.tensor(ctx, dtype=dtype)], dim=-1)
    ).reshape(-1)
    record("RNN hidden state", numpy_hidden, torch_hidden[-1].detach().numpy())
    record("RNN output", numpy_output, torch_prediction.detach().numpy())

    _, numpy_gradients = rnn.loss_and_grad(X, ctx, y)
    torch_y = torch.tensor(y, dtype=dtype)
    residual = torch_prediction - torch_y
    loss = torch.mean(torch.where(
        residual.abs() <= 0.5,
        0.5 * residual.square(),
        0.5 * residual.abs() - 0.125,
    ))
    loss = loss + 0.005 * (
        torch_rnn.weight_ih_l0.square().sum()
        + torch_rnn.weight_hh_l0.square().sum()
        + torch_head.weight.square().sum()
    )
    loss.backward()
    rnn_gradients = {
        "Wx": torch_rnn.weight_ih_l0.grad.detach().numpy().T,
        "Wh": torch_rnn.weight_hh_l0.grad.detach().numpy().T,
        "bh": torch_rnn.bias_ih_l0.grad.detach().numpy(),
        "Wo": torch_head.weight.grad.detach().numpy().reshape(-1),
        "bo": torch_head.bias.grad.detach().numpy(),
    }
    for name, value in rnn_gradients.items():
        record(f"RNN gradient {name}", numpy_gradients[name], value)

    rng = np.random.default_rng(102)
    X = rng.normal(size=(3, 5, 4))
    ctx = rng.normal(size=(3, 2))
    y = rng.normal(size=3)
    lstm = LSTM(hidden_units=3, weight_decay=0.01, seed=104)
    lstm._initialise(4, 2, 0.0)
    numpy_output, states = lstm.forward(X, ctx, cache=True)

    torch_lstm = torch.nn.LSTM(4, 3, batch_first=True, dtype=dtype)
    torch_head = torch.nn.Linear(5, 1, dtype=dtype)
    gates = ("i", "f", "g", "o")
    with torch.no_grad():
        torch_lstm.weight_ih_l0.copy_(torch.tensor(np.concatenate([
            lstm.parameters[f"Wx_{gate}"].T for gate in gates
        ], axis=0)))
        torch_lstm.weight_hh_l0.copy_(torch.tensor(np.concatenate([
            lstm.parameters[f"Wh_{gate}"].T for gate in gates
        ], axis=0)))
        torch_lstm.bias_ih_l0.copy_(torch.tensor(np.concatenate([
            lstm.parameters[f"b_{gate}"] for gate in gates
        ])))
        torch_lstm.bias_hh_l0.zero_()
        torch_head.weight.copy_(torch.tensor(lstm.parameters["Wo"][None, :]))
        torch_head.bias.copy_(torch.tensor(lstm.parameters["bo"]))
    torch_output, (torch_hidden, torch_cell) = torch_lstm(torch.tensor(X, dtype=dtype))
    torch_prediction = torch_head(
        torch.cat([torch_hidden[-1], torch.tensor(ctx, dtype=dtype)], dim=-1)
    ).reshape(-1)
    record("LSTM hidden state", states[-1][1], torch_hidden[-1].detach().numpy())
    record("LSTM cell state", states[-1][2], torch_cell[-1].detach().numpy())
    record("LSTM output", numpy_output, torch_prediction.detach().numpy())

    _, numpy_gradients = lstm.loss_and_grad(X, ctx, y)
    residual = torch_prediction - torch.tensor(y, dtype=dtype)
    loss = torch.mean(torch.where(
        residual.abs() <= 0.5,
        0.5 * residual.square(),
        0.5 * residual.abs() - 0.125,
    ))
    loss = loss + 0.005 * sum(
        parameter.square().sum()
        for parameter in (
            torch_lstm.weight_ih_l0,
            torch_lstm.weight_hh_l0,
            torch_head.weight,
        )
    )
    loss.backward()
    ih_gradient = torch_lstm.weight_ih_l0.grad.detach().numpy()
    hh_gradient = torch_lstm.weight_hh_l0.grad.detach().numpy()
    bias_gradient = torch_lstm.bias_ih_l0.grad.detach().numpy()
    torch_gradients = {}
    for offset, gate in enumerate(gates):
        torch_gradients[f"Wx_{gate}"] = ih_gradient[offset * 3:(offset + 1) * 3].T
        torch_gradients[f"Wh_{gate}"] = hh_gradient[offset * 3:(offset + 1) * 3].T
        torch_gradients[f"b_{gate}"] = bias_gradient[offset * 3:(offset + 1) * 3]
    torch_gradients["Wo"] = torch_head.weight.grad.detach().numpy().reshape(-1)
    torch_gradients["bo"] = torch_head.bias.grad.detach().numpy()
    for name, value in torch_gradients.items():
        record(f"LSTM gradient {name}", numpy_gradients[name], value)

    return differences
