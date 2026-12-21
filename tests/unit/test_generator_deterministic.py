from __future__ import annotations

import pytest

from actionlab_ablation_runner.engine.generator import generate_variants, select_baseline


def test_variant_generation_deterministic() -> None:
    ablations = {"optimizer": ["adam", "sgd"], "lr": [0.001, 0.01], "dropout": [0.1, 0.3]}
    first = generate_variants(ablations)
    second = generate_variants(ablations)
    assert [variant.model_dump() for variant in first] == [
        variant.model_dump() for variant in second
    ]
    assert len(first) == 8


def test_baseline_is_exact_and_independent_of_scores() -> None:
    variants = generate_variants({"optimizer": ["adam", "sgd"], "lr": [0.001]})
    baseline = {"optimizer": "sgd", "lr": 0.001}
    selected = select_baseline(variants, baseline)
    assert selected == next(v.name for v in variants if v.params == baseline)


def test_baseline_must_match_exactly_one_variant() -> None:
    variants = generate_variants({"optimizer": ["adam", "sgd"]})
    with pytest.raises(ValueError, match="found 0"):
        select_baseline(variants, {"optimizer": "adam", "lr": 0.001})
    with pytest.raises(ValueError, match="required"):
        select_baseline(variants, {})


def test_empty_and_duplicate_grids_are_rejected() -> None:
    with pytest.raises(ValueError, match="At least one"):
        generate_variants({})
    with pytest.raises(ValueError, match="non-empty list"):
        generate_variants({"optimizer": []})
    with pytest.raises(ValueError, match="Duplicate"):
        generate_variants({"optimizer": ["adam", "adam"]})
