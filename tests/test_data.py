"""Synthetic data tests."""

from __future__ import annotations

from deep_learning_learning.data import make_image_loader, make_sequence_loader


def test_image_loader_shape() -> None:
    features, labels = next(iter(make_image_loader(samples=8, batch_size=4)))

    assert list(features.shape) == [4, 1, 28, 28]
    assert list(labels.shape) == [4]


def test_sequence_loader_shape() -> None:
    features, labels = next(iter(make_sequence_loader(samples=8, batch_size=4)))

    assert list(features.shape) == [4, 20]
    assert list(labels.shape) == [4]
