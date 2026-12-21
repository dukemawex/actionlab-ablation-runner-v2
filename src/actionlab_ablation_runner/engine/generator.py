from __future__ import annotations

import hashlib
import itertools
import json
from typing import Any

from actionlab_ablation_runner.schemas import Variant


def _normalized_params(params: dict[str, Any]) -> str:
    return json.dumps(params, sort_keys=True, separators=(",", ":"))


def _hash_params(params: dict[str, Any]) -> str:
    normalized = _normalized_params(params)
    return hashlib.sha1(normalized.encode("utf-8"), usedforsecurity=False).hexdigest()[:10]


def generate_variants(ablations: dict[str, list[Any]]) -> list[Variant]:
    """Generate a deterministic Cartesian product and reject ambiguous grids."""
    if not ablations:
        raise ValueError("At least one ablation dimension is required")
    keys = sorted(ablations)
    if any(not key for key in keys):
        raise ValueError("Ablation names must be non-empty")
    if any(not isinstance(ablations[key], list) or not ablations[key] for key in keys):
        raise ValueError("Every ablation dimension must be a non-empty list")

    combos = itertools.product(*(ablations[key] for key in keys))
    variants: list[Variant] = []
    seen: set[str] = set()
    for combo in combos:
        params = {key: value for key, value in zip(keys, combo, strict=True)}
        normalized = _normalized_params(params)
        if normalized in seen:
            raise ValueError(f"Duplicate ablation parameters: {normalized}")
        seen.add(normalized)
        hash_id = _hash_params(params)
        name = "var_" + "_".join(f"{key}-{value}" for key, value in params.items())
        variants.append(Variant(name=f"{name}_{hash_id}", params=params, hash_id=hash_id))
    return variants


def select_baseline(variants: list[Variant], baseline: dict[str, Any]) -> str:
    """Resolve the configured control exactly, independently of observed scores."""
    if not baseline:
        raise ValueError("A baseline parameter set is required")
    matches = [variant for variant in variants if variant.params == baseline]
    if len(matches) != 1:
        raise ValueError(
            f"Baseline must match exactly one generated variant; found {len(matches)}"
        )
    return matches[0].name
