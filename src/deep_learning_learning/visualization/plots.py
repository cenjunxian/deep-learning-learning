"""Plot helpers for experiment history."""

from __future__ import annotations

from pathlib import Path


def plot_history(history: list[dict[str, float]], output_path: Path) -> None:
    """Plot training loss history."""

    import matplotlib.pyplot as plt

    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [item["epoch"] for item in history]
    losses = [item["loss"] for item in history]

    plt.figure(figsize=(6, 4))
    plt.plot(epochs, losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
