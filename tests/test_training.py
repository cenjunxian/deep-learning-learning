"""Training loop tests."""

from __future__ import annotations

from deep_learning_learning.data import make_image_loader, make_sequence_loader
from deep_learning_learning.models import CNNClassifier, ConvAutoEncoder, RNNClassifier
from deep_learning_learning.training import (
    evaluate_classifier,
    train_autoencoder,
    train_classifier,
)


def test_train_classifier_with_cnn() -> None:
    loader = make_image_loader(samples=8, batch_size=4)
    model = CNNClassifier()

    history = train_classifier(model, loader, epochs=1)

    assert len(history) == 1
    assert "loss" in history[0]


def test_train_classifier_with_rnn() -> None:
    loader = make_sequence_loader(samples=8, batch_size=4)
    model = RNNClassifier()

    history = train_classifier(model, loader, epochs=1)

    assert len(history) == 1


def test_evaluate_classifier() -> None:
    loader = make_image_loader(samples=8, batch_size=4)
    model = CNNClassifier()

    metrics = evaluate_classifier(model, loader)

    assert "accuracy" in metrics


def test_train_autoencoder() -> None:
    loader = make_image_loader(samples=8, batch_size=4)
    model = ConvAutoEncoder()

    history = train_autoencoder(model, loader, epochs=1)

    assert "mse" in history[0]
