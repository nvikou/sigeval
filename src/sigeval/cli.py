"""Command-line interface."""

from __future__ import annotations

import enum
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
from sigeval.compare import compare, metric_bounded, summarize
from sigeval.config import load_config
from sigeval.dataset import DatasetError, load_dataset
from sigeval.gate import GatePolicy, Status, evaluate_gate
from sigeval.importers import ImportFormatError, ImportOptions, build_run, read_systems, select
from sigeval.metrics import available, build_metric
from sigeval.report import comparison_html, comparison_markdown, summary_markdown
from sigeval.report.markdown import fmt, fmt_signed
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
            fmt(s.mean),
            f"[{fmt(s.ci.low)}, {fmt(s.ci.high)}]",
        )
    console.print(table)
    if result.error_rate:
        console.print(f"[yellow]error rate: {result.error_rate:.1%}[/]")


class ImportFormat(str, enum.Enum):
    promptfoo = "promptfoo"
    deepeval = "deepeval"
    table = "table"


class CaseIdChoice(str, enum.Enum):
    AUTO = "auto"
    INPUT = "input"
    NAME = "name"
    INDEX = "index"


def _split(values: list[str] | None) -> tuple[str, ...]:
    return tuple(v.strip() for item in values or [] for v in item.split(",") if v.strip())


@app.command("import")
def import_cmd(
    fmt: Annotated[
        ImportFormat, typer.Argument(metavar="FORMAT", help="promptfoo, deepeval or table.")
    ],
    source: Annotated[
        Path,
        typer.Argument(
            exists=True,
            metavar="FILE",
            help="The tool's results file (for deepeval, also the results folder).",
        ),
    ],
    out: Annotated[
        Path | None,
        typer.Option(
            "--out",
            "-o",
            help="Run JSON to write, or a directory to write one run per system found.",
        ),
    ] = None,
    system: Annotated[
        str | None,
        typer.Option(help="Import only this system (provider label or id, prompt, index)."),
    ] = None,
    name: Annotated[str | None, typer.Option(help="Run name (one system only).")] = None,
    case_id: Annotated[
        CaseIdChoice,
        typer.Option(
            "--case-id",
            help="How cases are matched across runs: by content (input), by the tool's "
            "case name (name), by position (index); auto picks the most stable one.",
        ),
    ] = CaseIdChoice.AUTO,
    tag_field: Annotated[
        list[str] | None,
        typer.Option("--tag-field", help="Metadata field, var or column to use as tags."),
    ] = None,
    lower_is_better: Annotated[
        list[str] | None,
        typer.Option("--lower-is-better", help="Metric(s) where lower is better."),
    ] = None,
    metrics: Annotated[
        list[str] | None,
        typer.Option("--metrics", help="Keep only these metrics (comma-separated)."),
    ] = None,
    id_column: Annotated[str | None, typer.Option(help="table: case id column.")] = None,
    question_column: Annotated[str | None, typer.Option(help="table: question column.")] = None,
    answer_column: Annotated[str | None, typer.Option(help="table: answer column.")] = None,
) -> None:
    """Convert another tool's results into sigeval runs, ready for `sigeval compare`."""
    options = ImportOptions(
        case_id=case_id.value,
        tag_fields=_split(tag_field),
        lower_is_better=_split(lower_is_better),
        metrics=_split(metrics),
        id_column=id_column,
        question_column=question_column,
        answer_column=answer_column,
    )
    try:
        systems = select(read_systems(fmt.value, source, options), system)
        if len(systems) > 1 and name:
            raise ImportFormatError(
                f"{len(systems)} systems found; --name needs --system to pick one."
            )
        to_dir = len(systems) > 1 or (out is not None and (out.is_dir() or out.suffix == ""))
        if len(systems) > 1 and out is not None and out.suffix and not out.is_dir():
            names = ", ".join(repr(s.name) for s in systems)
            raise ImportFormatError(
                f"{len(systems)} systems found ({names}): pick one with --system, "
                "or give a directory to --out to write one run per system."
            )
        built = [build_run(s, source, options, name) for s in systems]
    except ImportFormatError as exc:
        console.print(f"[red]import error:[/] {exc}")
        raise typer.Exit(2) from exc

    directory = (out or Path("runs")) if to_dir else None
    used: set[str] = set()
    for run_result, notes in built:
        if directory is not None:
            stem, n = _file_stem(run_result.metadata.name), 2
            while stem in used:
                stem, n = f"{_file_stem(run_result.metadata.name)}-{n}", n + 1
            used.add(stem)
            target = directory / f"{stem}.json"
        else:
            target = out or Path("runs") / f"{_file_stem(run_result.metadata.name)}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        run_result.save(str(target))
        _print_summary(run_result)
        for note in notes:
            console.print(f"[yellow]note:[/] {note}")
        console.print(f"[green]✓[/] wrote [bold]{target}[/]")


def _file_stem(text: str) -> str:
    stem = "".join(ch if ch.isalnum() or ch in "-_." else "-" for ch in text).strip("-.")
    return stem or "run"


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
            fmt(m.base_mean),
            fmt(m.cand_mean),
            fmt_signed(m.diff),
            f"[{fmt_signed(m.diff_ci.low)}, {fmt_signed(m.diff_ci.high)}]",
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
    skipped = []
    for metric in cand.metadata.metrics:
        if not metric_bounded(cand, metric):
            skipped.append(metric)
            continue
        b, c = base.scores(metric), cand.scores(metric)
        ids = sorted(set(b) & set(c))
        if len(ids) < 2:
            continue
        sd = float(np.std([c[i] - b[i] for i in ids], ddof=1))
        need = required_sample_size(max(sd, 1e-9), effect, alpha, target_power)
        style = "green" if need <= len(ids) else "yellow"
        table.add_row(metric, f"{sd:.3f}", str(len(ids)), f"[{style}]{need}[/]")
    console.print(table)
    if skipped:
        console.print(
            f"[dim]not shown (effect is in score units, these are raw values): "
            f"{', '.join(skipped)}[/]"
        )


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
