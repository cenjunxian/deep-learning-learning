"""Quickstart example for the project."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from deep_learning_learning.data import make_image_loader  # noqa: E402
from deep_learning_learning.models import CNNClassifier  # noqa: E402
from deep_learning_learning.training import train_classifier  # noqa: E402


def main() -> None:
    """Run a quick end-to-end experiment."""

    loader = make_image_loader(samples=32)
    model = CNNClassifier()
    history = train_classifier(model, loader, epochs=1)
    print(history[-1])


if __name__ == "__main__":
    main()
