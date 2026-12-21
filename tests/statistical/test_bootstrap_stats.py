from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from actionlab_ablation_runner.engine.stats import compute_significance


def frame() -> pd.DataFrame:
    rows = []
    for index in range(10):
        rows.append({
            "variant": "v1",
            "run_index": index,
            "seed": index,
            "accuracy": 0.8 + 0.001 * index,
            "f1": 0.78 + 0.001 * index,
        })
        rows.append({
            "variant": "v0",
            "run_index": index,
            "seed": index,
            "accuracy": 0.7 + 0.001 * index,
            "f1": 0.68 + 0.001 * index,
        })
    return pd.DataFrame(rows)


def test_statistical_outputs_use_observed_effect_and_adjusted_p(tmp_path) -> None:
    results = compute_significance(
        frame(), baseline_variant="v0", out_dir=tmp_path, seed=7, n_boot=100
    )
    assert results
    assert all(result.metric in {"accuracy", "f1"} for result in results)
    assert all(result.effect_size == pytest.approx(0.1) for result in results)
    assert all(result.p_adjusted >= result.p_value for result in results)
    assert all(
        result.significant == (result.p_adjusted < 0.05) for result in results
    )


def test_empty_frame_and_missing_baseline_are_rejected(tmp_path) -> None:
    with pytest.raises(ValueError, match="empty"):
        compute_significance(
            pd.DataFrame(columns=["variant", "accuracy", "f1"]),
            baseline_variant="v0",
            out_dir=tmp_path,
            seed=7,
        )
    with pytest.raises(ValueError, match="Baseline variant not found"):
        compute_significance(
            frame(), baseline_variant="missing", out_dir=tmp_path, seed=7
        )


def test_nan_and_small_samples_are_rejected(tmp_path) -> None:
    invalid = frame()
    invalid.loc[0, "accuracy"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        compute_significance(
            invalid, baseline_variant="v0", out_dir=tmp_path, seed=7, n_boot=10
        )
    with pytest.raises(ValueError, match="at least 2"):
        compute_significance(
            frame().groupby("variant", group_keys=False).head(1),
            baseline_variant="v0",
            out_dir=tmp_path,
            seed=7,
            n_boot=10,
        )


def test_constant_samples_have_defined_p_values(tmp_path) -> None:
    constant = pd.DataFrame({
        "variant": ["a", "a", "b", "b"],
        "accuracy": [0.5, 0.5, 0.5, 0.5],
        "f1": [0.4, 0.4, 0.6, 0.6],
    })
    results = compute_significance(
        constant, baseline_variant="a", out_dir=tmp_path, seed=7, n_boot=10
    )
    by_metric = {result.metric: result for result in results}
    assert by_metric["accuracy"].p_value == 1.0
    assert by_metric["f1"].p_value == 0.0
    assert by_metric["f1"].significant
