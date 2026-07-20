"""Transformer model export."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from deep_learning_learning.models import TransformerClassifier  # noqa: E402

__all__ = ["TransformerClassifier"]
