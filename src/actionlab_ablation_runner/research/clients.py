from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import httpx

from actionlab_ablation_runner.schemas import GeminiSection, SourceItem
from actionlab_ablation_runner.utils.retry import with_backoff


class TavilyClient:
    def __init__(self, api_key: str | None = None) -> None:
        self.api_key = api_key or os.getenv("TAVILY_API_KEY", "")

    @with_backoff
    def search_topic(self, topic: str) -> list[SourceItem]:
        if not self.api_key:
            raise RuntimeError("Missing TAVILY_API_KEY")
        with httpx.Client(timeout=30.0) as client:
            response = client.post(
                "https://api.tavily.com/search",
                json={
                    "api_key": self.api_key,
                    "query": topic,
                    "max_results": 5,
                    "search_depth": "advanced",
                },
            )
            response.raise_for_status()
            data = response.json()
        items: list[SourceItem] = []
        for result in data.get("results", []):
            items.append(
                SourceItem(
                    title=result.get("title", "untitled"),
                    url=result["url"],
                    snippet=result.get("content", ""),
                    topic=topic,
                )
            )
        return items


class OpenRouterClient:
    def __init__(
        self,
        api_key: str | None = None,
        model: str = "openrouter/openrouter:free",
    ) -> None:
        self.api_key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        self.model = model

    @with_backoff
    def generate_section(self, prompt: str) -> dict[str, Any]:
        if not self.api_key:
            raise RuntimeError("Missing OPENROUTER_API_KEY")
        endpoint = "https://openrouter.ai/api/v1/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
        }
        with httpx.Client(timeout=60.0) as client:
            response = client.post(endpoint, headers=headers, json=body)
            response.raise_for_status()
            result: dict[str, Any] = response.json()
            return result


def synthesize_research(
    sources: list[SourceItem],
    ablation_table_markdown: str,
    out_dir: Path,
    client: OpenRouterClient,
    *,
    empirical: bool = False,
) -> GeminiSection:
    citation_lines = "\n".join(f"- {s.title}: {s.url}" for s in sources)
    evidence = (
        "empirical experiment results"
        if empirical
        else "SYNTHETIC SIMULATION OUTPUT, not empirical model training or dataset results"
    )
    prompt = (
        "Produce JSON with keys abstract, methods, interpretation, hypothesis_framing, "
        "statistical_testing, threats_to_validity, ethical_considerations, citations. "
        f"The ablation table contains {evidence}; never misstate its provenance.\n"
        f"Interpret this ablation table:\n{ablation_table_markdown}\n"
        f"Use only these provided sources and cite only listed URLs:\n{citation_lines}"
    )
    raw = client.generate_section(prompt)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "openrouter_raw.json").write_text(
        json.dumps(raw, indent=2), encoding="utf-8"
    )
    try:
        text = raw["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise ValueError("OpenRouter response has no message content") from exc
    if not isinstance(text, str) or not text.strip():
        raise ValueError("OpenRouter message content must be a non-empty string")
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        text = "\n".join(lines[1:-1] if lines[-1].startswith("```") else lines[1:])
    section = GeminiSection.model_validate_json(text)

    allowed = {str(source.url).rstrip("/") for source in sources}
    cited = {str(url).rstrip("/") for url in section.citations}
    if not cited <= allowed:
        raise ValueError("Generated citations must be a subset of the provided sources")
    return section
