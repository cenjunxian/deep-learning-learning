"""Run CNN inference with a random input tensor."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deep_learning_learning.models import CNNClassifier  # noqa: E402


def main() -> None:
    """Run inference."""

    model = CNNClassifier()
    model.eval()
    inputs = torch.randn(1, 1, 28, 28)
    with torch.no_grad():
        logits = model(inputs)
    print(
        {
            "predicted_class": int(logits.argmax(dim=1).item()),
            "shape": list(logits.shape),
        }
    )


if __name__ == "__main__":
    main()
