from __future__ import annotations

import pytest
from pydantic import ValidationError

from actionlab_ablation_runner.schemas import ExperimentConfig


def valid(**overrides) -> dict:
    values = {
        "name": "test",
        "output_dir": "artifacts",
        "runs_per_variant": 2,
        "max_workers": 1,
        "base_seed": 1,
        "metrics": ["accuracy"],
        "baseline": {"optimizer": "adam"},
    }
    values.update(overrides)
    return values


def test_only_explicit_simulation_mode_is_supported() -> None:
    assert ExperimentConfig.model_validate(valid()).mode == "simulation"
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(valid(mode="empirical"))


def test_metrics_and_seed_are_validated() -> None:
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(valid(metrics=["accuracy", "accuracy"]))
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(valid(metrics=["loss"]))
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(valid(base_seed=-1))


def test_baseline_is_required() -> None:
    values = valid()
    del values["baseline"]
    with pytest.raises(ValidationError):
        ExperimentConfig.model_validate(values)
