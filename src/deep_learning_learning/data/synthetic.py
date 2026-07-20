"""Synthetic datasets for runnable CPU demos."""

from __future__ import annotations

import torch
from torch.utils.data import DataLoader, TensorDataset


def make_image_loader(
    *,
    samples: int = 64,
    channels: int = 1,
    height: int = 28,
    width: int = 28,
    classes: int = 10,
    batch_size: int = 16,
) -> DataLoader:
    """Create a synthetic image classification loader."""

    images = torch.randn(samples, channels, height, width)
    labels = torch.randint(0, classes, (samples,))
    return DataLoader(
        TensorDataset(images, labels), batch_size=batch_size, shuffle=True
    )


def make_sequence_loader(
    *,
    samples: int = 64,
    sequence_length: int = 20,
    vocab_size: int = 32,
    classes: int = 2,
    batch_size: int = 16,
) -> DataLoader:
    """Create a synthetic integer sequence classification loader."""

    sequences = torch.randint(0, vocab_size, (samples, sequence_length))
    labels = torch.randint(0, classes, (samples,))
    return DataLoader(
        TensorDataset(sequences, labels), batch_size=batch_size, shuffle=True
    )
