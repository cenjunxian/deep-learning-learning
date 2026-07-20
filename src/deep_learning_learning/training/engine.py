"""Reusable training loops."""

from __future__ import annotations

from collections.abc import Iterable

import torch
from torch import nn

from deep_learning_learning.evaluation import accuracy, reconstruction_mse


def train_classifier(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    epochs: int = 1,
    learning_rate: float = 1e-3,
    device: torch.device | None = None,
) -> list[dict[str, float]]:
    """Train a classification model for a few CPU-friendly epochs."""

    selected_device = device or torch.device("cpu")
    model.to(selected_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.CrossEntropyLoss()
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        total_accuracy = 0.0
        steps = 0
        for features, labels in loader:
            features = features.to(selected_device)
            labels = labels.to(selected_device)
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item())
            total_accuracy += accuracy(logits.detach(), labels)
            steps += 1

        history.append(
            {
                "epoch": float(epoch + 1),
                "loss": total_loss / max(steps, 1),
                "accuracy": total_accuracy / max(steps, 1),
            }
        )
    return history


@torch.no_grad()
def evaluate_classifier(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    device: torch.device | None = None,
) -> dict[str, float]:
    """Evaluate a classifier."""

    selected_device = device or torch.device("cpu")
    model.eval()
    model.to(selected_device)
    total_accuracy = 0.0
    steps = 0
    for features, labels in loader:
        features = features.to(selected_device)
        labels = labels.to(selected_device)
        logits = model(features)
        total_accuracy += accuracy(logits, labels)
        steps += 1
    return {"accuracy": total_accuracy / max(steps, 1)}


def train_autoencoder(
    model: nn.Module,
    loader: Iterable[tuple[torch.Tensor, torch.Tensor]],
    *,
    epochs: int = 1,
    learning_rate: float = 1e-3,
    device: torch.device | None = None,
) -> list[dict[str, float]]:
    """Train an autoencoder using image inputs as reconstruction targets."""

    selected_device = device or torch.device("cpu")
    model.to(selected_device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()
    history: list[dict[str, float]] = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0.0
        steps = 0
        for features, _ in loader:
            features = features.to(selected_device)
            optimizer.zero_grad()
            reconstructed = model(features)
            loss = criterion(reconstructed, features)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1

        history.append(
            {
                "epoch": float(epoch + 1),
                "loss": total_loss / max(steps, 1),
                "mse": reconstruction_mse(reconstructed.detach(), features.detach()),
            }
        )
    return history
