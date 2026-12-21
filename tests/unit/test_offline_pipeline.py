from __future__ import annotations

import json

from actionlab_ablation_runner import orchestrator
from actionlab_ablation_runner.schemas import GeminiSection, SourceItem


class FakeTavily:
    def __init__(self) -> None:
        self.calls = 0

    def search_topic(self, topic: str) -> list[SourceItem]:
        self.calls += 1
        return [SourceItem(
            title="Method source",
            url="https://example.com/method",
            snippet="Snippet",
            topic=topic,
        )]


class FakeOpenRouter:
    def __init__(self) -> None:
        self.calls = 0

    def generate_section(self, prompt: str) -> dict:
        self.calls += 1
        assert "SYNTHETIC SIMULATION OUTPUT" in prompt
        section = GeminiSection(
            abstract="Simulated abstract",
            methods="Synthetic formula",
            interpretation="Not empirical",
            hypothesis_framing="Test hypothesis",
            statistical_testing="Welch and bootstrap with Holm correction",
            threats_to_validity="Synthetic values have no empirical validity",
            ethical_considerations="Do not present simulation as evidence",
            citations=["https://example.com/method"],
        )
        return {"choices": [{"message": {"content": section.model_dump_json()}}]}


def test_pipeline_preserves_configured_baseline_and_paper_is_offline(
    tmp_path, monkeypatch
) -> None:
    output = tmp_path / "artifacts"
    config = tmp_path / "config.yaml"
    config.write_text(f"""
experiment:
  name: offline-test
  output_dir: {output}
  runs_per_variant: 2
  max_workers: 2
  base_seed: 11
  mode: simulation
  baseline:
    optimizer: sgd
    lr: 0.001
    dropout: 0.1
  metrics: [accuracy, f1]
ablations:
  optimizer: [adam, sgd]
  lr: [0.001]
  dropout: [0.1]
research:
  min_sources: 1
  query_topics: [testing]
""", encoding="utf-8")
    tavily = FakeTavily()
    openrouter = FakeOpenRouter()
    monkeypatch.setattr(orchestrator, "TavilyClient", lambda: tavily)
    monkeypatch.setattr(orchestrator, "OpenRouterClient", lambda: openrouter)

    orchestrator.run_pipeline(str(config))
    metadata = json.loads((output / "run_metadata.json").read_text(encoding="utf-8"))
    assert metadata["empirical"] is False
    assert "optimizer-sgd" in metadata["baseline_variant"]
    assert "optimizer-adam" in metadata["best_variant"]
    assert "Best simulated variant" in orchestrator.summarize(str(config))
    assert "Simulation only" in (output / "paper.typ").read_text(encoding="utf-8")
    stats = json.loads((output / "stat_tests.json").read_text(encoding="utf-8"))
    assert all(result["compared_to"] == metadata["baseline_variant"] for result in stats)

    calls = (tavily.calls, openrouter.calls)
    (output / "paper.typ").unlink()
    rendered = orchestrator.render_paper(str(config))
    assert rendered.exists()
    assert (tavily.calls, openrouter.calls) == calls
