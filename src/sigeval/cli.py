"""Command-line interface."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Annotated

import numpy as np
import typer
from rich.console import Console
from rich.progress import BarColumn, MofNCompleteColumn, Progress, TimeElapsedColumn
from rich.table import Table

from sigeval import __version__
from sigeval.cache import PredictionCache
from sigeval.compare import compare, summarize
from sigeval.config import load_config
from sigeval.dataset import DatasetError, load_dataset
from sigeval.gate import GatePolicy, Status, evaluate_gate
from sigeval.metrics import available, build_metric
from sigeval.report import comparison_html, comparison_markdown, summary_markdown
from sigeval.runner import Runner
from sigeval.stats import required_sample_size
from sigeval.targets import build_target
from sigeval.types import RunResult

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Statistically rigorous evaluation and CI regression gating for LLM/RAG systems.",
)
console = Console()
STATUS_STYLE = {
    Status.PASS: "green",
    Status.IMPROVED: "bold blue",
    Status.WARN: "yellow",
    Status.FAIL: "bold red",
}


def _version(value: bool) -> None:
    if value:
        console.print(f"sigeval {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Annotated[
        bool, typer.Option("--version", callback=_version, is_eager=True, help="Show version.")
    ] = False,
) -> None:
    """sigeval CLI."""


@app.command()
def run(
    config: Annotated[Path, typer.Argument(exists=True, help="Experiment YAML.")],
    out: Annotated[Path | None, typer.Option("--out", "-o", help="Run JSON output.")] = None,
    overrides: Annotated[
        list[str] | None, typer.Option("--set", help="Override, e.g. target.params.top_k=1")
    ] = None,
    name: Annotated[str | None, typer.Option(help="Run name (defaults to config name).")] = None,
    no_cache: Annotated[bool, typer.Option("--no-cache", help="Disable the cache.")] = False,
    limit: Annotated[int | None, typer.Option(help="Evaluate only the first N cases.")] = None,
) -> None:
    """Run an experiment and write the per-case results to JSON."""
    cfg = load_config(config, overrides)
    try:
        dataset = load_dataset(cfg.dataset).filter(cfg.tags, limit or cfg.limit)
    except DatasetError as exc:
        console.print(f"[red]dataset error:[/] {exc}")
        raise typer.Exit(2) from exc

    target = build_target(cfg.target)
    metrics = [build_metric(m) for m in cfg.metrics]
    cache = None if no_cache or not cfg.cache else PredictionCache(cfg.cache)
    runner = Runner(target, metrics, cfg.run.options(), cache)
    run_name = name or cfg.name

    with Progress(
        "[progress.description]{task.description}",
        BarColumn(),
        MofNCompleteColumn(),
        TimeElapsedColumn(),
        console=console,
        transient=True,
    ) as progress:
        task = progress.add_task(f"evaluating {run_name}", total=len(dataset))
        result = runner.run(
            dataset, name=run_name, progress=lambda d, _t: progress.update(task, completed=d)
        )

    out = out or Path("runs") / f"{run_name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    result.save(str(out))
    if cache is not None:
        console.print(f"[dim]cache: {cache.hits} hits, {cache.misses} misses[/]")
        cache.close()
    _print_summary(result)
    console.print(f"[green]✓[/] wrote [bold]{out}[/]")


def _print_summary(result: RunResult) -> None:
    table = Table(
        title=f"{result.metadata.name} · {len(result.results)} cases", title_justify="left"
    )
    for col in ("metric", "n", "mean", "95% CI"):
        table.add_column(col, justify="left" if col == "metric" else "right")
    for s in summarize(result):
        table.add_row(
            s.metric + (" ↑" if s.higher_is_better else " ↓"),
            str(s.n),
            f"{s.mean:.3f}",
            f"[{s.ci.low:.3f}, {s.ci.high:.3f}]",
        )
    console.print(table)
    if result.error_rate:
        console.print(f"[yellow]error rate: {result.error_rate:.1%}[/]")


@app.command("compare")
def compare_cmd(
    baseline: Annotated[Path, typer.Argument(exists=True, help="Baseline run JSON.")],
    candidate: Annotated[Path, typer.Argument(exists=True, help="Candidate run JSON.")],
    policy: Annotated[
        Path | None, typer.Option(help="YAML with a `gate:` section (experiment config works).")
    ] = None,
    md: Annotated[Path | None, typer.Option(help="Write a Markdown report here.")] = None,
    html: Annotated[Path | None, typer.Option(help="Write an HTML report here.")] = None,
    alpha: Annotated[float | None, typer.Option(help="Override the significance level.")] = None,
    seed: Annotated[int, typer.Option(help="Resampling seed.")] = 0,
    no_fail: Annotated[
        bool, typer.Option("--no-fail", help="Always exit 0 (report only).")
    ] = False,
) -> None:
    """Paired statistical comparison + quality gate. Exits 1 when the gate fails."""
    base, cand = RunResult.load(str(baseline)), RunResult.load(str(candidate))
    pol = GatePolicy.from_yaml(policy) if policy else GatePolicy()
    if alpha is not None:
        pol = pol.model_copy(update={"alpha": alpha})
    cmp = compare(base, cand, alpha=pol.alpha, seed=seed)
    gate = evaluate_gate(cmp, pol)

    table = Table(title=f"{base.metadata.name} → {cand.metadata.name}", title_justify="left")
    for col in ("metric", "base", "cand", "Δ", "CI", "p (Holm)", "status"):
        table.add_column(col, justify="left" if col in {"metric", "status"} else "right")
    checks = gate.by_metric()
    for m in cmp.metrics:
        st = checks.get(m.metric)
        table.add_row(
            m.metric,
            f"{m.base_mean:.3f}",
            f"{m.cand_mean:.3f}",
            f"{m.diff:+.3f}",
            f"[{m.diff_ci.low:+.3f}, {m.diff_ci.high:+.3f}]",
            f"{m.p_adjusted:.4f}",
            f"[{STATUS_STYLE[st.status]}]{st.status.value}[/]" if st else "–",
        )
    console.print(table)
    for chk in gate.checks:
        if chk.status in {Status.FAIL, Status.WARN}:
            console.print(
                f"[{STATUS_STYLE[chk.status]}]{chk.status.value}[/] {chk.metric}: {chk.message}"
            )
    for w in cmp.warnings:
        console.print(f"[yellow]warning:[/] {w}")

    report_md = comparison_markdown(cmp, gate)
    if md:
        md.parent.mkdir(parents=True, exist_ok=True)
        md.write_text(report_md, encoding="utf-8")
    if html:
        html.parent.mkdir(parents=True, exist_ok=True)
        html.write_text(comparison_html(cmp, gate, pol.default_max_regression), encoding="utf-8")
    summary_file = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary_file:
        with open(summary_file, "a", encoding="utf-8") as fh:
            fh.write(report_md)

    verdict = "[bold green]GATE PASSED[/]" if gate.passed else "[bold red]GATE FAILED[/]"
    console.print(verdict)
    if not gate.passed and not no_fail:
        raise typer.Exit(1)


@app.command()
def summary(
    run_file: Annotated[Path, typer.Argument(exists=True, help="Run JSON.")],
    md: Annotated[Path | None, typer.Option(help="Write Markdown here.")] = None,
) -> None:
    """Means and bootstrap CIs for a single run."""
    result = RunResult.load(str(run_file))
    _print_summary(result)
    if md:
        md.write_text(summary_markdown(result, summarize(result)), encoding="utf-8")


@app.command()
def power(
    baseline: Annotated[Path, typer.Argument(exists=True)],
    candidate: Annotated[Path, typer.Argument(exists=True)],
    effect: Annotated[float, typer.Option(help="Smallest effect you care to detect.")] = 0.02,
    alpha: Annotated[float, typer.Option()] = 0.05,
    target_power: Annotated[float, typer.Option("--power")] = 0.8,
) -> None:
    """How many cases are needed to detect `effect`, from the observed paired variance."""
    base, cand = RunResult.load(str(baseline)), RunResult.load(str(candidate))
    table = Table(title=f"Sample size to detect Δ={effect} (α={alpha}, power={target_power})")
    for col in ("metric", "sd(Δ)", "current n", "required n"):
        table.add_column(col, justify="left" if col == "metric" else "right")
    for metric in cand.metadata.metrics:
        b, c = base.scores(metric), cand.scores(metric)
        ids = sorted(set(b) & set(c))
        if len(ids) < 2:
            continue
        sd = float(np.std([c[i] - b[i] for i in ids], ddof=1))
        need = required_sample_size(max(sd, 1e-9), effect, alpha, target_power)
        style = "green" if need <= len(ids) else "yellow"
        table.add_row(metric, f"{sd:.3f}", str(len(ids)), f"[{style}]{need}[/]")
    console.print(table)


@app.command()
def metrics() -> None:
    """List available metrics."""
    table = Table(title="Available metrics", title_justify="left")
    table.add_column("name")
    table.add_column("dir", justify="center")
    table.add_column("description")
    for name, cls in available().items():
        table.add_row(name, "↑" if cls.higher_is_better else "↓", cls.description)
    console.print(table)


@app.command()
def validate(dataset: Annotated[Path, typer.Argument(exists=True)]) -> None:
    """Validate a JSONL dataset."""
    try:
        ds = load_dataset(dataset)
    except DatasetError as exc:
        console.print(f"[red]✗[/] {exc}")
        raise typer.Exit(1) from exc
    with_ref = sum(c.reference is not None for c in ds)
    with_rel = sum(bool(c.relevant_doc_ids) for c in ds)
    console.print(
        f"[green]✓[/] {len(ds)} cases · {with_ref} with reference · "
        f"{with_rel} with relevant_doc_ids · tags: {', '.join(ds.tags) or '–'} · hash {ds.hash}"
    )


if __name__ == "__main__":  # pragma: no cover
    app()
