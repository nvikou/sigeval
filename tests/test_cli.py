"""End-to-end tests of the CLI on the bundled demo."""

from __future__ import annotations

import json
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


PF = DEMO.parent / "promptfoo" / "results"
FIXTURES = Path(__file__).parent / "fixtures"


def test_import_then_compare_promptfoo(tmp_path: Path) -> None:
    for name in ("baseline", "candidate"):
        res = cli.invoke(
            app,
            [
                "import",
                "promptfoo",
                str(PF / f"{name}.json"),
                "-o",
                str(tmp_path / f"{name}.json"),
                "--tag-field",
                "topic",
            ],
        )
        assert res.exit_code == 0, res.output
        assert "wrote" in plain(res.output)
    res = cli.invoke(
        app,
        [
            "compare",
            str(tmp_path / "baseline.json"),
            str(tmp_path / "candidate.json"),
            "--md",
            str(tmp_path / "r.md"),
            "--html",
            str(tmp_path / "r.html"),
        ],
    )
    assert res.exit_code == 1
    assert "Looks better, but is not significant" in (tmp_path / "r.html").read_text()
    report = (tmp_path / "r.md").read_text()
    assert "`conciseness` ↑" in report
    assert "❌ fail" in report
    assert "| geography |" in report
    assert "Looks better, but is not significant" in report
    assert "`pass_rate` +0.033" in report
    res = cli.invoke(
        app,
        [
            "power",
            str(tmp_path / "baseline.json"),
            str(tmp_path / "candidate.json"),
            "--effect",
            "0.03",
        ],
    )
    assert res.exit_code == 0
    text = plain(res.output)
    assert "1173" in text
    assert "not shown" in text
    assert "latency_ms" in text


def test_import_multiple_systems(tmp_path: Path) -> None:
    src = str(FIXTURES / "promptfoo_two_providers.json")
    res = cli.invoke(app, ["import", "promptfoo", src, "-o", str(tmp_path / "one.json")])
    assert res.exit_code == 2
    assert "pick one with --system" in plain(res.output)
    res = cli.invoke(app, ["import", "promptfoo", src, "-o", str(tmp_path / "all")])
    assert res.exit_code == 0, res.output
    assert sorted(p.name for p in (tmp_path / "all").iterdir()) == [
        "baseline.json",
        "candidate.json",
    ]
    out = tmp_path / "cand.json"
    res = cli.invoke(
        app,
        ["import", "promptfoo", src, "--system", "candidate", "--name", "pr-42", "-o", str(out)],
    )
    assert res.exit_code == 0, res.output
    assert RunResult.load(str(out)).metadata.name == "pr-42"
    assert "errored" in plain(res.output)
    res = cli.invoke(app, ["import", "promptfoo", src, "--name", "x"])
    assert res.exit_code == 2
    assert "--name needs --system" in plain(res.output)


def test_import_deepeval_and_table_options(tmp_path: Path) -> None:
    out = tmp_path / "de.json"
    res = cli.invoke(
        app,
        [
            "import",
            "deepeval",
            str(FIXTURES / "deepeval_test_run.json"),
            "-o",
            str(out),
            "--metrics",
            "brevity,word_overlap",
            "--lower-is-better",
            "brevity",
        ],
    )
    assert res.exit_code == 0, res.output
    run = RunResult.load(str(out))
    assert run.metadata.metrics == ("word_overlap", "brevity")
    assert run.metadata.metric_info["brevity"]["higher_is_better"] is False
    table = tmp_path / "scores.csv"
    table.write_text("question,f1\nq1,0.5\nq2,0.75\n")
    res = cli.invoke(app, ["import", "table", str(table), "-o", str(tmp_path / "runs")])
    assert res.exit_code == 0, res.output
    assert (tmp_path / "runs" / "scores.json").exists()
    res = cli.invoke(app, ["import", "table", str(table), "--id-column", "missing"])
    assert res.exit_code == 2


def test_import_keeps_runs_whose_names_collide(tmp_path: Path) -> None:
    rows = [
        {
            "provider": {"id": "a", "label": "same/name"},
            "promptIdx": 0,
            "testIdx": 0,
            "vars": {"q": "x"},
            "success": True,
            "score": 1,
            "response": {"output": "x"},
        },
        {
            "provider": {"id": "b", "label": "same:name"},
            "promptIdx": 1,
            "testIdx": 0,
            "vars": {"q": "x"},
            "success": False,
            "score": 0,
            "response": {"output": "y"},
        },
    ]
    src = tmp_path / "pf.json"
    src.write_text(json.dumps(rows))
    out = tmp_path / "runs.d"
    out.mkdir()
    res = cli.invoke(app, ["import", "promptfoo", str(src), "-o", str(out)])
    assert res.exit_code == 0, res.output
    assert sorted(p.name for p in out.iterdir()) == ["same-name-2.json", "same-name.json"]
