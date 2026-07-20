"""AutoEncoder model for reconstruction demos."""

from __future__ import annotations

import torch
from torch import nn


class ConvAutoEncoder(nn.Module):
    """A small convolutional autoencoder for 28x28 grayscale images."""

    def __init__(self, in_channels: int = 1) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(16, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(8, 16, kernel_size=2, stride=2),
            nn.ReLU(),
            nn.ConvTranspose2d(16, in_channels, kernel_size=2, stride=2),
            nn.Sigmoid(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Run a forward pass."""

        encoded = self.encoder(inputs)
        return self.decoder(encoded)
