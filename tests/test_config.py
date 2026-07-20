"""Configuration tests."""

from __future__ import annotations

from deep_learning_learning.config import ExperimentConfig


def test_config_roundtrip(runtime_dir) -> None:
    path = runtime_dir / "config.json"
    config = ExperimentConfig(model_name="cnn", epochs=2)

    config.save(path)
    loaded = ExperimentConfig.load(path)

    assert loaded.model_name == "cnn"
    assert loaded.epochs == 2
