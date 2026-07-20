"""Model shape tests."""

from __future__ import annotations

import torch

from deep_learning_learning.models import (
    CNNClassifier,
    ConvAutoEncoder,
    LSTMClassifier,
    RNNClassifier,
    TransformerClassifier,
)


def test_cnn_output_shape() -> None:
    model = CNNClassifier()

    assert list(model(torch.randn(2, 1, 28, 28)).shape) == [2, 10]


def test_rnn_output_shape() -> None:
    model = RNNClassifier()

    assert list(model(torch.randint(0, 32, (2, 20))).shape) == [2, 2]


def test_lstm_output_shape() -> None:
    model = LSTMClassifier()

    assert list(model(torch.randint(0, 32, (2, 20))).shape) == [2, 2]


def test_transformer_output_shape() -> None:
    model = TransformerClassifier()

    assert list(model(torch.randint(0, 32, (2, 20))).shape) == [2, 2]


def test_autoencoder_output_shape() -> None:
    model = ConvAutoEncoder()

    assert list(model(torch.randn(2, 1, 28, 28)).shape) == [2, 1, 28, 28]
