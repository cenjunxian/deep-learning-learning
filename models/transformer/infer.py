"""Run Transformer inference with a random token sequence."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deep_learning_learning.models import TransformerClassifier  # noqa: E402


def main() -> None:
    """Run inference."""

    model = TransformerClassifier()
    model.eval()
    inputs = torch.randint(0, 32, (1, 20))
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
