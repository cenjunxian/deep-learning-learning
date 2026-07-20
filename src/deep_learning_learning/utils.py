"""General utilities."""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducible demos."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device(preferred: str = "cpu") -> torch.device:
    """Return the selected torch device."""

    if preferred == "cuda" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable model parameters."""

    return sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )


def detach_to_cpu(value: torch.Tensor) -> Any:
    """Detach a tensor and move it to CPU."""

    return value.detach().cpu()
