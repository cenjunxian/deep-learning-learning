"""Transformer encoder model for sequence classification demos."""

from __future__ import annotations

import math

import torch
from torch import nn


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding."""

    def __init__(self, embedding_dim: int, max_length: int = 128) -> None:
        super().__init__()
        positions = torch.arange(max_length).unsqueeze(1)
        div_terms = torch.exp(
            torch.arange(0, embedding_dim, 2) * (-math.log(10000.0) / embedding_dim)
        )
        encoding = torch.zeros(max_length, embedding_dim)
        encoding[:, 0::2] = torch.sin(positions * div_terms)
        encoding[:, 1::2] = torch.cos(positions * div_terms)
        self.register_buffer("encoding", encoding.unsqueeze(0))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Add positional information to embeddings."""

        return inputs + self.encoding[:, : inputs.size(1)]


class TransformerClassifier(nn.Module):
    """A small Transformer encoder classifier."""

    def __init__(
        self,
        vocab_size: int = 32,
        embedding_dim: int = 32,
        num_heads: int = 4,
        hidden_dim: int = 64,
        num_layers: int = 1,
        num_classes: int = 2,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.position = PositionalEncoding(embedding_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run a forward pass."""

        embedded = self.position(self.embedding(inputs))
        encoded = self.encoder(embedded)
        pooled = encoded.mean(dim=1)
        return self.classifier(pooled)
