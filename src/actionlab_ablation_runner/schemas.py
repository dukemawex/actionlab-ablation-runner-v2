from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, HttpUrl, field_validator


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    output_dir: str
    runs_per_variant: int = Field(ge=1)
    max_workers: int = Field(ge=1)
    base_seed: int = Field(ge=0)
    metrics: list[str]
    mode: Literal["simulation"] = "simulation"
    baseline: dict[str, Any]

    @field_validator("metrics")
    @classmethod
    def validate_metrics(cls, metrics: list[str]) -> list[str]:
        if not metrics or len(set(metrics)) != len(metrics):
            raise ValueError("metrics must be non-empty and unique")
        unsupported = set(metrics) - {"accuracy", "f1"}
        if unsupported:
            raise ValueError(f"Unsupported metrics: {sorted(unsupported)}")
        return metrics


class ResearchConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    min_sources: int = Field(ge=1)
    query_topics: list[str] = Field(min_length=1)


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment: ExperimentConfig
    ablations: dict[str, list[Any]]
    research: ResearchConfig


class Variant(BaseModel):
    name: str
    params: dict[str, Any]
    hash_id: str


class RunMetric(BaseModel):
    variant: str
    run_index: int = Field(ge=0)
    seed: int = Field(ge=0)
    accuracy: float = Field(ge=0, le=1)
    f1: float = Field(ge=0, le=1)
    simulated: bool = True


class StatTestResult(BaseModel):
    variant: str
    compared_to: str
    metric: str
    p_value: float = Field(ge=0, le=1)
    p_adjusted: float = Field(ge=0, le=1)
    effect_size: float
    ci_low: float
    ci_high: float
    significant: bool


class SourceItem(BaseModel):
    title: str
    url: HttpUrl
    snippet: str
    topic: str


class GeminiSection(BaseModel):
    abstract: str
    methods: str
    interpretation: str
    hypothesis_framing: str
    statistical_testing: str
    threats_to_validity: str
    ethical_considerations: str
    citations: list[HttpUrl]


class TelemetryEvent(BaseModel):
    timestamp: datetime
    event: str
    payload: dict[str, Any]
