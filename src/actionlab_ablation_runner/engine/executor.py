from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from actionlab_ablation_runner.schemas import ExperimentConfig, RunMetric, Variant


def _variant_seed(base_seed: int, variant_hash: str, run_index: int) -> int:
    return base_seed + int(variant_hash[:8], 16) + run_index


def _single_run(config: ExperimentConfig, variant: Variant, run_index: int) -> RunMetric:
    """Evaluate the explicit synthetic formula for one simulated run.

    This function does not train a model or measure a dataset. Callers must keep
    its output labeled as simulated and must not present it as empirical research.
    """
    seed = _variant_seed(config.base_seed, variant.hash_id, run_index)
    rng = np.random.default_rng(seed)
    lr = float(variant.params.get("lr", 0.001))
    dropout = float(variant.params.get("dropout", 0.1))
    optimizer = str(variant.params.get("optimizer", "adam"))
    if not np.isfinite(lr) or lr < 0:
        raise ValueError("lr must be finite and non-negative")
    if not np.isfinite(dropout) or not 0 <= dropout <= 1:
        raise ValueError("dropout must be finite and between 0 and 1")
    if optimizer not in {"adam", "sgd"}:
        raise ValueError(f"Unsupported simulated optimizer: {optimizer}")

    opt_bonus = 0.01 if optimizer == "adam" else -0.005
    accuracy = float(
        0.75 + opt_bonus + (0.01 - lr) + (0.25 - dropout) * 0.03 + rng.normal(0, 0.005)
    )
    f1 = float(accuracy - 0.02 + rng.normal(0, 0.004))
    return RunMetric(
        variant=variant.name,
        run_index=run_index,
        seed=seed,
        accuracy=float(np.clip(accuracy, 0, 1)),
        f1=float(np.clip(f1, 0, 1)),
        simulated=True,
    )


def run_experiments(
    config: ExperimentConfig, variants: list[Variant], out_dir: Path
) -> pd.DataFrame:
    """Run the deterministic simulator; the returned rows are not empirical data."""
    if not variants:
        raise ValueError("At least one variant is required")
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [
        (variant, run_index)
        for variant in variants
        for run_index in range(config.runs_per_variant)
    ]
    # Each worker owns a local RNG. Mutating process-global random state in
    # threads would make nominally deterministic runs schedule-dependent.
    with ThreadPoolExecutor(max_workers=config.max_workers) as executor:
        rows = list(
            executor.map(lambda args: _single_run(config, args[0], args[1]), jobs)
        )
    frame = pd.DataFrame([row.model_dump() for row in rows])
    frame.to_csv(out_dir / "ablations.csv", index=False)
    return frame
