from __future__ import annotations

import numpy as np
import pytest

from sigeval.compare import compare, summarize
from sigeval.gate import GatePolicy, Status, evaluate_gate
from sigeval.report import comparison_html, comparison_markdown, summary_markdown

from .conftest import MakeRun


def paired(rng: np.random.Generator, n: int, shift: float) -> tuple[list[float], list[float]]:
    base = np.clip(rng.beta(5, 3, size=n), 0, 1)
    cand = np.clip(base + shift + rng.normal(0, 0.05, size=n), 0, 1)
    return base.tolist(), cand.tolist()


def test_detects_significant_regression(make_run: MakeRun, rng: np.random.Generator) -> None:
    b, c = paired(rng, 80, -0.10)
    cmp = compare(make_run({"acc": b}, "base"), make_run({"acc": c}, "cand"))
    m = cmp.metrics[0]
    assert m.diff == pytest.approx(np.mean(c) - np.mean(b))
    assert m.diff_ci.high < 0
    assert m.p_adjusted < 0.001
    gate = evaluate_gate(cmp, GatePolicy())
    assert not gate.passed
    assert gate.by_metric()["acc"].status is Status.FAIL


def test_noise_only_passes(make_run: MakeRun, rng: np.random.Generator) -> None:
    b, c = paired(rng, 60, 0.0)
    gate = evaluate_gate(compare(make_run({"acc": b}), make_run({"acc": c})), GatePolicy())
    assert gate.passed


def test_underpowered_drop_warns_and_strict_fails(make_run: MakeRun) -> None:
    b = [1.0] * 10
    c = [1.0] * 9 + [0.0]  # -0.1 mean drop, driven by a single case
    cmp = compare(make_run({"acc": b}), make_run({"acc": c}))
    lax = evaluate_gate(cmp, GatePolicy())
    assert lax.by_metric()["acc"].status is Status.WARN
    assert "minimum detectable effect" in lax.by_metric()["acc"].message
    assert lax.passed
    assert not evaluate_gate(cmp, GatePolicy(strict=True)).passed


def test_absolute_thresholds(make_run: MakeRun) -> None:
    run = make_run(
        {"acc": [0.5, 0.6, 0.55], "latency_ms": [300.0, 310.0, 290.0]},
        info={"latency_ms": {"higher_is_better": False, "bounded": False}},
    )
    cmp = compare(run, run)
    policy = GatePolicy.from_dict({"metrics": {"acc": {"min": 0.8}, "latency_ms": {"max": 250}}})
    checks = evaluate_gate(cmp, policy).by_metric()
    assert checks["acc"].status is Status.FAIL
    assert checks["latency_ms"].status is Status.FAIL


def test_lower_is_better_direction(make_run: MakeRun, rng: np.random.Generator) -> None:
    info = {"latency_ms": {"higher_is_better": False, "bounded": False}}
    base = rng.normal(100, 5, 50)
    faster = base - 20
    cmp = compare(
        make_run({"latency_ms": base.tolist()}, info=info),
        make_run({"latency_ms": faster.tolist()}, info=info),
    )
    m = cmp.metrics[0]
    assert m.diff < 0
    assert m.improvement > 0
    gate = evaluate_gate(
        cmp, GatePolicy.from_dict({"metrics": {"latency_ms": {"max_regression": 5}}})
    )
    assert gate.by_metric()["latency_ms"].status is Status.IMPROVED


def test_holm_is_applied_across_metrics(make_run: MakeRun, rng: np.random.Generator) -> None:
    b1, c1 = paired(rng, 30, -0.03)
    b2, c2 = paired(rng, 30, 0.0)
    cmp = compare(make_run({"a": b1, "b": b2}), make_run({"a": c1, "b": c2}))
    for m in cmp.metrics:
        assert m.p_adjusted >= m.p_value


def test_missing_values_are_paired_correctly(make_run: MakeRun) -> None:
    base = make_run({"acc": [1.0, None, 0.0, 1.0]})
    cand = make_run({"acc": [1.0, 1.0, None, 0.0]})
    assert compare(base, cand).metrics[0].n == 2


def test_dataset_mismatch_warns(make_run: MakeRun) -> None:
    cmp = compare(
        make_run({"a": [1.0, 0.0]}, dataset_hash="x"), make_run({"a": [1.0, 0.0]}, dataset_hash="y")
    )
    assert any("different dataset" in w for w in cmp.warnings)


def test_missing_metric_raises(make_run: MakeRun) -> None:
    with pytest.raises(ValueError, match="missing"):
        compare(make_run({"a": [1.0, 0.0]}), make_run({"b": [1.0, 0.0]}), metrics=["a"])


def test_gate_flags_missing_gated_metric(make_run: MakeRun) -> None:
    run = make_run({"a": [1.0, 0.0, 1.0]})
    gate = evaluate_gate(compare(run, run), GatePolicy.from_dict({"metrics": {"zzz": {}}}))
    assert gate.by_metric()["zzz"].status is Status.FAIL


def test_error_rate_gate(make_run: MakeRun) -> None:
    base = make_run({"a": [1.0] * 10})
    cand = make_run({"a": [1.0] * 10}, errors=[True] + [False] * 9)
    gate = evaluate_gate(compare(base, cand), GatePolicy(max_error_rate=0.05))
    assert gate.by_metric()["target_errors"].status is Status.FAIL


def test_slices(make_run: MakeRun) -> None:
    tags = [["x"]] * 6 + [["y"]] * 6
    base = make_run({"a": [1.0] * 12}, tags=tags)
    cand = make_run({"a": [1.0] * 6 + [0.0] * 6}, tags=tags)
    slices = {s.tag: s for s in compare(base, cand).metrics[0].slices}
    assert slices["x"].diff == 0
    assert slices["y"].diff == -1
    assert slices["y"].n == 6


def test_reports_render(make_run: MakeRun, rng: np.random.Generator) -> None:
    b, c = paired(rng, 40, -0.1)
    tags = [["t1"] if i % 2 else ["t2"] for i in range(40)]
    base, cand = make_run({"acc": b}, "base", tags=tags), make_run({"acc": c}, "cand", tags=tags)
    cmp = compare(base, cand)
    gate = evaluate_gate(cmp, GatePolicy())
    md = comparison_markdown(cmp, gate)
    assert "❌ **FAIL**" in md
    assert "Most regressed cases" in md
    assert "| t1 |" in md
    html = comparison_html(cmp, gate)
    assert html.startswith("<!DOCTYPE html>")
    assert "<svg" in html
    assert "FAIL" in html
    assert "## 🧪 sigeval · `base`" in summary_markdown(base, summarize(base))


def test_html_escapes_user_content(make_run: MakeRun) -> None:
    run = make_run({"<script>": [1.0, 0.0, 1.0]})
    html = comparison_html(compare(run, run), None)
    assert "<script>" not in html.split("<style>")[1]


def test_unbounded_metrics_are_gated_only_with_a_rule(make_run: MakeRun) -> None:
    info = {"latency_ms": {"higher_is_better": False, "bounded": False}}
    base = make_run(
        {"acc": [0.5] * 30, "latency_ms": [100.0 + i % 3 for i in range(30)]}, info=info
    )
    cand = make_run(
        {"acc": [0.5] * 30, "latency_ms": [180.0 + i % 3 for i in range(30)]}, info=info
    )
    cmp = compare(base, cand)
    assert "latency_ms" not in evaluate_gate(cmp, GatePolicy()).by_metric()
    ruled = GatePolicy.from_dict({"metrics": {"acc": {}, "latency_ms": {"max_regression": 50}}})
    assert evaluate_gate(cmp, ruled).by_metric()["latency_ms"].status is Status.FAIL


def test_tiny_values_are_readable() -> None:
    from sigeval.report.markdown import fmt, fmt_signed

    assert fmt(4.2e-06) == "4.20e-06"
    assert fmt_signed(3e-06) == "+3.00e-06"
    assert fmt(0.0) == "0.000"
    assert fmt(1234.5) == "1,234"
