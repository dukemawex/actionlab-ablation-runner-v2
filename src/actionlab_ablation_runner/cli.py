from __future__ import annotations

from pathlib import Path

import typer
from rich import print

from actionlab_ablation_runner.orchestrator import render_paper, run_pipeline, summarize

app = typer.Typer(help="ActionLab ablation runner")


def _config_path(config: Path | None) -> Path:
    return config or Path("config.yaml")


@app.command()
def run(config: Path | None = None) -> None:
    run_pipeline(str(_config_path(config)))
    print("[green]Simulated pipeline completed; output is not empirical[/green]")


@app.command("summarize")
def summarize_cmd(config: Path | None = None) -> None:
    message = summarize(str(_config_path(config)))
    print(message)


@app.command("paper")
def paper_cmd(config: Path | None = None) -> None:
    output = render_paper(str(_config_path(config)))
    print(f"[blue]Saved artifacts rendered at {output}[/blue]")


if __name__ == "__main__":
    app()
