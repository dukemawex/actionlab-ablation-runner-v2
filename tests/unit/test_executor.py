from __future__ import annotations

import numpy as np
import pytest

from actionlab_ablation_runner.engine.executor import run_experiments
from actionlab_ablation_runner.engine.generator import generate_variants
from actionlab_ablation_runner.schemas import ExperimentConfig


def config() -> ExperimentConfig:
    return ExperimentConfig(
        name="simulation-test",
        output_dir="unused",
        runs_per_variant=3,
        max_workers=2,
        base_seed=17,
        metrics=["accuracy", "f1"],
        baseline={"optimizer": "adam", "lr": 0.001, "dropout": 0.1},
    )


def test_parallel_simulation_is_deterministic_and_labeled(tmp_path) -> None:
    variants = generate_variants(
        {"optimizer": ["adam", "sgd"], "lr": [0.001], "dropout": [0.1]}
    )
    first = run_experiments(config(), variants, tmp_path / "first")
    second = run_experiments(config(), variants, tmp_path / "second")
    assert first.equals(second)
    assert first["simulated"].all()
    assert first[["accuracy", "f1"]].apply(
        lambda column: column.between(0, 1).all()
    ).all()


def test_simulation_does_not_mutate_global_numpy_random_state(tmp_path) -> None:
    variants = generate_variants({"optimizer": ["adam"], "lr": [0.001], "dropout": [0.1]})
    np.random.seed(123)
    expected = np.random.random(4)
    np.random.seed(123)
    run_experiments(config(), variants, tmp_path)
    actual = np.random.random(4)
    np.testing.assert_array_equal(actual, expected)


def test_invalid_simulation_parameters_are_rejected(tmp_path) -> None:
    variants = generate_variants({"optimizer": ["adam"], "lr": [0.001], "dropout": [1.5]})
    with pytest.raises(ValueError, match="dropout"):
        run_experiments(config(), variants, tmp_path)
