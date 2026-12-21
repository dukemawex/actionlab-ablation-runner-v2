from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_ind

from actionlab_ablation_runner.schemas import StatTestResult


def _finite_values(values: np.ndarray, label: str, minimum_size: int = 1) -> np.ndarray:
    array = np.asarray(values, dtype=float)
    if array.ndim != 1 or array.size < minimum_size:
        raise ValueError(f"{label} must be one-dimensional with at least {minimum_size} values")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} contains NaN or infinite values")
    return array


def _bootstrap_effect_ci(
    a: np.ndarray, b: np.ndarray, seed: int, n_boot: int = 2000
) -> tuple[float, float, float]:
    """Return the observed mean difference and a percentile bootstrap CI."""
    a = _finite_values(a, "a")
    b = _finite_values(b, "b")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ValueError("n_boot must be a positive integer")

    rng = np.random.default_rng(seed)
    differences = np.empty(n_boot, dtype=float)
    for index in range(n_boot):
        a_sample = rng.choice(a, size=a.size, replace=True)
        b_sample = rng.choice(b, size=b.size, replace=True)
        differences[index] = float(a_sample.mean() - b_sample.mean())
    low, high = np.quantile(differences, [0.025, 0.975])
    effect = float(a.mean() - b.mean())
    return effect, float(low), float(high)


def _welch_p_value(a: np.ndarray, b: np.ndarray) -> float:
    # Welch's test is undefined for two zero-variance samples. Define the
    # degenerate cases explicitly instead of serializing NaN as a result.
    if np.all(a == a[0]) and np.all(b == b[0]):
        return 1.0 if float(a.mean()) == float(b.mean()) else 0.0
    p_value = float(ttest_ind(a, b, equal_var=False).pvalue)
    if not np.isfinite(p_value):
        raise ValueError("Welch test produced a non-finite p-value")
    return p_value


def _apply_holm_correction(results: list[StatTestResult]) -> None:
    ordered = sorted(range(len(results)), key=lambda index: results[index].p_value)
    running_max = 0.0
    total = len(results)
    for rank, index in enumerate(ordered):
        adjusted = min(1.0, (total - rank) * results[index].p_value)
        running_max = max(running_max, adjusted)
        results[index].p_adjusted = running_max
    for result in results:
        result.significant = result.p_adjusted < 0.05


def compute_significance(
    df: pd.DataFrame,
    baseline_variant: str,
    out_dir: Path,
    seed: int,
    metrics: list[str] | None = None,
    n_boot: int = 2000,
) -> list[StatTestResult]:
    """Compare every variant with a fixed baseline and correct for multiplicity."""
    metric_names = metrics or ["accuracy", "f1"]
    if not metric_names or len(set(metric_names)) != len(metric_names):
        raise ValueError("metrics must be non-empty and unique")
    required = {"variant", *metric_names}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    if df.empty:
        raise ValueError("Cannot compute significance from an empty frame")
    if df["variant"].isna().any() or (df["variant"].astype(str).str.len() == 0).any():
        raise ValueError("variant values must be non-empty")

    baseline = df[df["variant"] == baseline_variant]
    if baseline.empty:
        raise ValueError(f"Baseline variant not found: {baseline_variant}")

    results: list[StatTestResult] = []
    for variant in sorted(df["variant"].unique()):
        if variant == baseline_variant:
            continue
        current = df[df["variant"] == variant]
        for metric in metric_names:
            a = _finite_values(
                current[metric].to_numpy(), f"{variant}.{metric}", minimum_size=2
            )
            b = _finite_values(
                baseline[metric].to_numpy(),
                f"{baseline_variant}.{metric}",
                minimum_size=2,
            )
            p_value = _welch_p_value(a, b)
            effect, low, high = _bootstrap_effect_ci(
                a, b, seed=seed + len(results), n_boot=n_boot
            )
            results.append(
                StatTestResult(
                    variant=variant,
                    compared_to=baseline_variant,
                    metric=metric,
                    p_value=p_value,
                    p_adjusted=p_value,
                    effect_size=effect,
                    ci_low=low,
                    ci_high=high,
                    significant=False,
                )
            )

    _apply_holm_correction(results)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = [result.model_dump() for result in results]
    (out_dir / "stat_tests.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False), encoding="utf-8"
    )
    return results
