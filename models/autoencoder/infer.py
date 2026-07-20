"""Run AutoEncoder inference with a random image tensor."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deep_learning_learning.models import ConvAutoEncoder  # noqa: E402


def main() -> None:
    """Run inference."""

    model = ConvAutoEncoder()
    model.eval()
    inputs = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        outputs = model(inputs)
    print({"reconstruction_shape": list(outputs.shape)})


if __name__ == "__main__":
    main()
