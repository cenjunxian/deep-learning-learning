"""A small PyTorch basics demo."""

from __future__ import annotations

import torch
from torch import nn


def main() -> None:
    """Run the basics demo."""

    x = torch.tensor([[1.0], [2.0], [3.0], [4.0]])
    y = 2 * x + 1
    model = nn.Linear(1, 1)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    criterion = nn.MSELoss()

    for _ in range(5):
        optimizer.zero_grad()
        prediction = model(x)
        loss = criterion(prediction, y)
        loss.backward()
        optimizer.step()

    print({"loss": float(loss.item()), "weight": float(model.weight.item())})


if __name__ == "__main__":
    main()
