from __future__ import annotations

from pathlib import Path

from actionlab_ablation_runner.schemas import GeminiSection


def write_typst(section: GeminiSection, out_file: Path, *, empirical: bool = False) -> None:
    """Write a report with an explicit evidence label.

    Simulation output is never allowed to masquerade as an empirical paper.
    """
    out_file.parent.mkdir(parents=True, exist_ok=True)
    citations = "\n".join(f"- {url}" for url in section.citations)
    title = "ActionLab Ablation Report" if empirical else "ActionLab Simulated Ablation Report"
    evidence_warning = "" if empirical else (
        "> *Simulation only:* these values come from a synthetic formula, not from "
        "model training or a dataset. They are not empirical research findings.\n\n"
    )
    content = f"""= {title}

{evidence_warning}== Abstract
{section.abstract}

== Hypothesis Framing
{section.hypothesis_framing}

== Methods
{section.methods}

== Statistical Testing
{section.statistical_testing}

== Interpretation
{section.interpretation}

== Threats to Validity
{section.threats_to_validity}

== Ethical Considerations
{section.ethical_considerations}

== References
{citations}
"""
    out_file.write_text(content, encoding="utf-8")
