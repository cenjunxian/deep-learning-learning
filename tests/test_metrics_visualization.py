"""Metric and visualization tests."""

from __future__ import annotations

import torch

from deep_learning_learning.evaluation import accuracy, reconstruction_mse
from deep_learning_learning.visualization import plot_history


def test_accuracy() -> None:
    logits = torch.tensor([[0.1, 0.9], [0.8, 0.2]])
    labels = torch.tensor([1, 0])

    assert accuracy(logits, labels) == 1.0


def test_reconstruction_mse() -> None:
    value = reconstruction_mse(torch.zeros(1, 1), torch.ones(1, 1))

    assert value == 1.0


def test_plot_history(runtime_dir) -> None:
    output = runtime_dir / "history.png"

    plot_history([{"epoch": 1.0, "loss": 0.5}], output)

    assert output.exists()
