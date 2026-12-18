"""End-to-end tests of the CLI on the bundled demo."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from typer.testing import CliRunner

from sigeval.cli import app
from sigeval.types import RunResult

from .conftest import DEMO

cli = CliRunner()
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


def plain(text: str) -> str:
    """Strip ANSI codes: Rich colours output when FORCE_COLOR is set (Colab, some CIs)."""
    return _ANSI.sub("", text)


@pytest.fixture(scope="module")
def runs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    tmp = tmp_path_factory.mktemp("runs")
    out = {}
    for name in ("baseline", "candidate"):
        path = tmp / f"{name}.json"
        res = cli.invoke(
            app,
            [
                "run",
                str(DEMO / f"{name}.yaml"),
                "-o",
                str(path),
                "--no-cache",
                "--set",
                "target.params.simulated_latency_ms=0",
            ],
        )
        assert res.exit_code == 0, res.output
        out[name] = path
    return out


def test_version() -> None:
    res = cli.invoke(app, ["--version"])
    assert res.exit_code == 0
    assert "sigeval" in plain(res.output)


def test_run_writes_complete_results(runs: dict[str, Path]) -> None:
    run = RunResult.load(str(runs["baseline"]))
    assert len(run.results) == 40
    assert run.error_rate == 0
    assert "recall_at_k@3" in run.metadata.metrics
    assert run.metadata.target["code_hash"]


def test_compare_fails_on_regression(
    runs: dict[str, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    md, html = tmp_path / "r.md", tmp_path / "r.html"
    res = cli.invoke(
        app,
        [
            "compare",
            str(runs["baseline"]),
            str(runs["candidate"]),
            "--policy",
            str(DEMO / "baseline.yaml"),
            "--md",
            str(md),
            "--html",
            str(html),
        ],
    )
    assert res.exit_code == 1, res.output
    assert "GATE FAILED" in plain(res.output)
    assert "token_f1" in md.read_text()
    assert html.read_text().startswith("<!DOCTYPE html>")
    assert summary.read_text() == md.read_text()


def test_compare_no_fail_flag(runs: dict[str, Path]) -> None:
    res = cli.invoke(
        app,
        [
            "compare",
            str(runs["baseline"]),
            str(runs["candidate"]),
            "--policy",
            str(DEMO / "baseline.yaml"),
            "--no-fail",
        ],
    )
    assert res.exit_code == 0


def test_self_comparison_passes(runs: dict[str, Path]) -> None:
    res = cli.invoke(
        app,
        [
            "compare",
            str(runs["baseline"]),
            str(runs["baseline"]),
            "--policy",
            str(DEMO / "baseline.yaml"),
        ],
    )
    assert res.exit_code == 0, res.output
    assert "GATE PASSED" in plain(res.output)


def test_power_summary_metrics_validate(runs: dict[str, Path], tmp_path: Path) -> None:
    assert cli.invoke(app, ["power", str(runs["baseline"]), str(runs["candidate"])]).exit_code == 0
    md = tmp_path / "s.md"
    assert cli.invoke(app, ["summary", str(runs["baseline"]), "--md", str(md)]).exit_code == 0
    assert "token_f1" in md.read_text()
    assert cli.invoke(app, ["metrics"]).exit_code == 0
    assert cli.invoke(app, ["validate", str(DEMO / "dataset.jsonl")]).exit_code == 0


def test_validate_reports_bad_dataset(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jsonl"
    bad.write_text("{nope}\n")
    res = cli.invoke(app, ["validate", str(bad)])
    assert res.exit_code == 1


def test_cache_used_on_second_run(tmp_path: Path) -> None:
    args = [
        "run",
        str(DEMO / "baseline.yaml"),
        "-o",
        str(tmp_path / "r.json"),
        "--set",
        f"cache={tmp_path / 'c.sqlite'}",
        "--set",
        "target.params.simulated_latency_ms=0",
        "--limit",
        "5",
    ]
    cli.invoke(app, args)
    res = cli.invoke(app, args)
    assert "5 hits" in plain(res.output)
