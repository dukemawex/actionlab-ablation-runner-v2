from __future__ import annotations

import json

import pytest

from actionlab_ablation_runner.paper.typst_writer import write_typst
from actionlab_ablation_runner.research.clients import synthesize_research
from actionlab_ablation_runner.schemas import GeminiSection, SourceItem


def section(citation: str = "https://example.com/source") -> GeminiSection:
    return GeminiSection(
        abstract="Abstract",
        methods="Methods",
        interpretation="Interpretation",
        hypothesis_framing="Hypothesis",
        statistical_testing="Statistics",
        threats_to_validity="Threats",
        ethical_considerations="Ethics",
        citations=[citation],
    )


class FakeClient:
    def __init__(self, payload: GeminiSection) -> None:
        self.payload = payload
        self.prompt = ""

    def generate_section(self, prompt: str) -> dict:
        self.prompt = prompt
        return {
            "choices": [{
                "message": {
                    "content": f"```json\n{self.payload.model_dump_json()}\n```"
                }
            }]
        }


def source() -> SourceItem:
    return SourceItem(
        title="Source",
        url="https://example.com/source",
        snippet="Snippet",
        topic="Topic",
    )


def test_research_accepts_fenced_json_and_enforces_citation_allowlist(tmp_path) -> None:
    client = FakeClient(section())
    result = synthesize_research(
        [source()], "| accuracy |\n| 0.5 |", tmp_path, client  # type: ignore[arg-type]
    )
    assert result.abstract == "Abstract"
    assert "SYNTHETIC SIMULATION OUTPUT" in client.prompt

    unrelated = FakeClient(section("https://attacker.example/invented"))
    with pytest.raises(ValueError, match="subset"):
        synthesize_research(
            [source()], "table", tmp_path, unrelated  # type: ignore[arg-type]
        )


def test_typst_output_always_labels_simulation(tmp_path) -> None:
    simulated = tmp_path / "simulated.typ"
    empirical = tmp_path / "empirical.typ"
    write_typst(section(), simulated)
    write_typst(section(), empirical, empirical=True)
    assert "Simulation only" in simulated.read_text(encoding="utf-8")
    assert "Synthetic" not in empirical.read_text(encoding="utf-8")
    assert "= ActionLab Ablation Report" in empirical.read_text(encoding="utf-8")


def test_research_rejects_missing_message_content(tmp_path) -> None:
    class EmptyClient:
        def generate_section(self, prompt: str) -> dict:
            return {"choices": []}

    with pytest.raises(ValueError, match="no message content"):
        synthesize_research(
            [source()], "table", tmp_path, EmptyClient()  # type: ignore[arg-type]
        )


def test_section_json_round_trip() -> None:
    payload = json.loads(section().model_dump_json())
    assert GeminiSection.model_validate(payload).citations[0].host == "example.com"
