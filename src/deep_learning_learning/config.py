"""Experiment configuration objects."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ExperimentConfig:
    """Basic experiment settings shared by all demos."""

    model_name: str
    batch_size: int = 16
    epochs: int = 1
    learning_rate: float = 1e-3
    seed: int = 42
    device: str = "cpu"

    def to_dict(self) -> dict[str, Any]:
        """Serialize the configuration."""

        return asdict(self)

    def save(self, path: Path) -> None:
        """Save the configuration as JSON."""

        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> ExperimentConfig:
        """Load a configuration from JSON."""

        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("Experiment config must be a JSON object.")
        return cls(**payload)
