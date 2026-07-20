"""Train the AutoEncoder demo on synthetic image data."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deep_learning_learning.data import make_image_loader  # noqa: E402
from deep_learning_learning.models import ConvAutoEncoder  # noqa: E402
from deep_learning_learning.training import train_autoencoder  # noqa: E402
from deep_learning_learning.utils import count_parameters, set_seed  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command line arguments."""

    parser = argparse.ArgumentParser(description="Train an AutoEncoder demo.")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    return parser.parse_args()


def main() -> None:
    """Run training."""

    args = parse_args()
    set_seed(42)
    loader = make_image_loader(batch_size=args.batch_size)
    model = ConvAutoEncoder()
    history = train_autoencoder(
        model,
        loader,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
    )
    print(f"model=autoencoder parameters={count_parameters(model)}")
    print(history[-1])


if __name__ == "__main__":
    main()
