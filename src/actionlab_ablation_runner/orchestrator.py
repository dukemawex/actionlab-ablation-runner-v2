from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from actionlab_ablation_runner.engine.config import load_config
from actionlab_ablation_runner.engine.executor import run_experiments
from actionlab_ablation_runner.engine.generator import generate_variants, select_baseline
from actionlab_ablation_runner.engine.stats import compute_significance
from actionlab_ablation_runner.paper.typst_writer import write_typst
from actionlab_ablation_runner.research.clients import OpenRouterClient, TavilyClient
from actionlab_ablation_runner.research.pipeline import generate_paper_sections
from actionlab_ablation_runner.schemas import GeminiSection, TelemetryEvent
from actionlab_ablation_runner.utils.logging import get_logger

logger = get_logger(__name__)


def run_pipeline(config_path: str = "config.yaml") -> None:
    """Run the explicitly configured simulator and optional paid research APIs."""
    config = load_config(config_path)
    out_dir = Path(config.experiment.output_dir)
    variants = generate_variants(config.ablations)
    baseline_variant = select_baseline(variants, config.experiment.baseline)
    logger.info(
        "generated_variants",
        extra={"extra_payload": {"count": len(variants), "mode": config.experiment.mode}},
    )

    metrics_frame = run_experiments(config.experiment, variants, out_dir)
    metric_names = config.experiment.metrics
    summary = metrics_frame.groupby("variant")[metric_names].mean()
    (out_dir / "metrics.json").write_text(summary.to_json(indent=2), encoding="utf-8")

    selection_metric = metric_names[0]
    best_variant = str(summary[selection_metric].idxmax())
    metadata = {
        "empirical": False,
        "mode": config.experiment.mode,
        "baseline_variant": baseline_variant,
        "best_variant": best_variant,
        "selection_metric": selection_metric,
        "metrics": metric_names,
        "variants": len(variants),
        "runs_per_variant": config.experiment.runs_per_variant,
    }
    (out_dir / "run_metadata.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )

    stats = compute_significance(
        metrics_frame,
        baseline_variant=baseline_variant,
        out_dir=out_dir,
        seed=config.experiment.base_seed,
        metrics=metric_names,
    )

    # These clients can consume paid external services. They are called only
    # from an explicit local/manual run, never from default push CI.
    tavily = TavilyClient()
    openrouter = OpenRouterClient()
    section = generate_paper_sections(config, metrics_frame, out_dir, tavily, openrouter)
    (out_dir / "section.json").write_text(
        section.model_dump_json(indent=2), encoding="utf-8"
    )
    write_typst(section, out_dir / "paper.typ", empirical=False)

    events = [
        TelemetryEvent(
            timestamp=datetime.now(UTC),
            event="simulated_run_completed",
            payload={"variants": len(variants), "empirical": False},
        ),
        TelemetryEvent(
            timestamp=datetime.now(UTC),
            event="stat_tests_generated",
            payload={"count": len(stats)},
        ),
    ]
    (out_dir / "telemetry.json").write_text(
        json.dumps([event.model_dump(mode="json") for event in events], indent=2),
        encoding="utf-8",
    )


def render_paper(config_path: str = "config.yaml") -> Path:
    """Render saved artifacts without rerunning experiments or external APIs."""
    config = load_config(config_path)
    out_dir = Path(config.experiment.output_dir)
    section_file = out_dir / "section.json"
    metadata_file = out_dir / "run_metadata.json"
    if not section_file.exists() or not metadata_file.exists():
        raise FileNotFoundError(
            "Saved section.json and run_metadata.json are required; run the pipeline first"
        )
    section = GeminiSection.model_validate_json(section_file.read_text(encoding="utf-8"))
    metadata = json.loads(metadata_file.read_text(encoding="utf-8"))
    output = out_dir / "paper.typ"
    write_typst(section, output, empirical=bool(metadata.get("empirical", False)))
    return output


def summarize(config_path: str = "config.yaml") -> str:
    config = load_config(config_path)
    out_dir = Path(config.experiment.output_dir)
    metrics = json.loads((out_dir / "metrics.json").read_text(encoding="utf-8"))
    metadata = json.loads((out_dir / "run_metadata.json").read_text(encoding="utf-8"))
    best_variant = metadata["best_variant"]
    selection_metric = metadata["selection_metric"]
    value = metrics[selection_metric][best_variant]
    label = "Best variant" if metadata.get("empirical") else "Best simulated variant"
    return f"{label}: {best_variant} with {selection_metric}={value:.4f}"
