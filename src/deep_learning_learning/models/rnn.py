"""RNN model for sequence classification demos."""

from __future__ import annotations

import torch
from torch import nn


class RNNClassifier(nn.Module):
    """A simple vanilla RNN classifier."""

    def __init__(
        self,
        vocab_size: int = 32,
        embedding_dim: int = 16,
        hidden_dim: int = 32,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.rnn = nn.RNN(embedding_dim, hidden_dim, batch_first=True)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run a forward pass."""

        embedded = self.embedding(inputs)
        _, hidden = self.rnn(embedded)
        return self.classifier(hidden[-1])
