"""Evaluation metrics."""

from __future__ import annotations

import torch


def accuracy(logits: torch.Tensor, labels: torch.Tensor) -> float:
    """Compute classification accuracy."""

    predictions = logits.argmax(dim=1)
    return float((predictions == labels).float().mean().item())


def reconstruction_mse(prediction: torch.Tensor, target: torch.Tensor) -> float:
    """Compute reconstruction mean squared error."""

    return float(torch.mean((prediction - target) ** 2).item())
