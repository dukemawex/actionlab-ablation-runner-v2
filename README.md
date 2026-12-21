# actionlab-ablation-runner

Deterministic ablation-grid and statistical-reporting toolkit. **The current executor is an explicit synthetic simulator, not model training and not an empirical experiment engine.** Its output must not be presented as measured research findings.

## Features
- Config-driven Cartesian ablation generation with stable variant IDs.
- Exact, score-independent baseline selection.
- Deterministic local RNGs that are safe under parallel simulation.
- Welch tests, bootstrap effect intervals, and Holm-corrected significance.
- Optional Tavily source retrieval and OpenRouter section synthesis.
- Citation allowlisting and prominent simulation labels in metadata, API responses, CLI summaries, and Typst output.
- CLI (`actionlab run|summarize|paper`) and FastAPI endpoint.
- Offline push CI. Paid APIs and Pages deployment require a separate manually confirmed workflow.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .[dev]
pytest
```

`pytest` excludes live integration tests by default. The unit and pipeline tests mock all external services.

## Simulated run and artifacts

Review `config.yaml`, especially `experiment.mode: simulation` and `experiment.baseline`, then explicitly run:

```bash
actionlab run --config config.yaml
```

This command calls Tavily and OpenRouter after generating local artifacts and can consume paid API credits. Set `TAVILY_API_KEY` and `OPENROUTER_API_KEY` only when you intend to make those calls.

Generated files under `artifacts/`:

- `ablations.csv`: synthetic rows with `simulated=true`.
- `metrics.json` and `run_metadata.json`: summaries and explicit `empirical: false` provenance.
- `stat_tests.json`: raw and Holm-adjusted p-values, observed effects, and intervals.
- `sources.json`, `openrouter_raw.json`, and `section.json`: research artifacts.
- `paper.typ`: report labeled as simulation, never as an empirical result.
- `telemetry.json`: local run events.

Render an already saved `section.json` without rerunning experiments or external APIs:

```bash
actionlab paper --config config.yaml
actionlab summarize --config config.yaml
```

## Manual side-effecting CI

`.github/workflows/manual-side-effects.yml` has no push trigger. Live integration tests, the full simulated pipeline with paid APIs, and Pages deployment run only through manual dispatch with `confirm_side_effects=true` and their configured environment approvals.

## Reproducibility scope

The simulator is useful for testing grid generation, statistics, and reporting plumbing. It provides no evidence about a real model, dataset, or research hypothesis. A future empirical executor must supply real training/evaluation code, dataset provenance, and a separate provenance label before removing simulation warnings.
