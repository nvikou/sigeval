"""GitHub-flavoured Markdown reports (PR comments, job summaries)."""

from __future__ import annotations

import math

from sigeval.compare import Comparison, MetricComparison, MetricSummary
from sigeval.gate import GateResult, Status
from sigeval.types import RunResult

ICON = {
    Status.PASS: "✅ pass",
    Status.IMPROVED: "🚀 improved",
    Status.WARN: "⚠️ warn",
    Status.FAIL: "❌ fail",
}


def fmt(x: float) -> str:
    """3 decimals for scores, thousands separators for large values (ms), scientific
    notation for tiny non-zero ones (per-call costs in USD)."""
    if math.isnan(x):
        return "–"
    if x != 0 and abs(x) < 0.001:
        return f"{x:.2e}"
    return f"{x:.3f}" if abs(x) < 100 else f"{x:,.0f}"


def fmt_signed(x: float) -> str:
    return ("+" if x >= 0 else "") + fmt(x)


def fmt_p(p: float) -> str:
    return "<0.001" if p < 0.001 else f"{p:.3f}"


def _excerpt(text: str, n: int = 80) -> str:
    text = " ".join(text.split()).replace("|", "\\|")
    return text if len(text) <= n else text[: n - 1] + "…"


def summary_markdown(run: RunResult, summaries: list[MetricSummary]) -> str:
    m = run.metadata
    lines = [
        f"## 🧪 sigeval · `{m.name}`",
        "",
        f"{len(run.results)} cases · error rate {run.error_rate:.1%} · "
        f"dataset `{m.dataset_hash}` · target `{m.target_fingerprint}`"
        + (f" · commit `{m.git_sha}`" if m.git_sha else ""),
        "",
        "| Metric | n | Mean | 95% CI | Direction |",
        "|---|---:|---:|---|:---:|",
    ]
    for s in summaries:
        arrow = "↑" if s.higher_is_better else "↓"
        lines.append(
            f"| `{s.metric}` | {s.n} | **{fmt(s.mean)}** | "
            f"[{fmt(s.ci.low)}, {fmt(s.ci.high)}] | {arrow} |"
        )
    return "\n".join(lines) + "\n"


def _row(mc: MetricComparison, status: Status | None) -> str:
    arrow = "↑" if mc.higher_is_better else "↓"
    ci = mc.diff_ci
    return (
        f"| `{mc.metric}` {arrow} | {fmt(mc.base_mean)} | {fmt(mc.cand_mean)} | "
        f"**{fmt_signed(ci.estimate)}** [{fmt_signed(ci.low)}, {fmt_signed(ci.high)}] | "
        f"{fmt_p(mc.p_adjusted)} | {mc.effect_size:+.2f} | {fmt(mc.mde)} | "
        f"{ICON[status] if status else '–'} |"
    )


def unproven_gains(
    cmp: Comparison, gate: GateResult, minimum: float = 0.01
) -> list[MetricComparison]:
    """Gated score metrics that improved by at least ``minimum`` without significance."""
    checks = gate.by_metric()
    return [
        mc
        for mc in cmp.metrics
        if mc.bounded
        and mc.improvement >= minimum
        and mc.p_adjusted >= cmp.alpha
        and mc.metric in checks
        and checks[mc.metric].status is Status.PASS
    ]


def comparison_markdown(cmp: Comparison, gate: GateResult | None = None) -> str:
    checks = gate.by_metric() if gate else {}
    level = round((1 - cmp.alpha) * 100)
    lines = ["## 🧪 sigeval · candidate vs baseline", ""]
    if gate:
        n_fail = sum(c.status is Status.FAIL for c in gate.checks)
        n_warn = sum(c.status is Status.WARN for c in gate.checks)
        verdict = "✅ **PASS**" if gate.passed else "❌ **FAIL**"
        lines.append(f"### Verdict: {verdict} — {n_fail} failed, {n_warn} warning(s)")
        lines.append("")
    n = max((m.n for m in cmp.metrics), default=0)
    b, c = cmp.baseline.metadata, cmp.candidate.metadata
    lines += [
        f"`{b.name}` → `{c.name}` · {n} paired cases · α = {cmp.alpha} "
        "(Holm-adjusted, paired sign-flip test, BCa bootstrap CI)",
        "",
        f"| Metric | Baseline | Candidate | Δ [{level}% CI] | p (Holm) | d_z | MDE | Status |",
        "|---|---:|---:|---|---:|---:|---:|:---|",
    ]
    lines += [
        _row(mc, checks[mc.metric].status if mc.metric in checks else None) for mc in cmp.metrics
    ]

    if gate:
        notes = [c for c in gate.checks if c.status in {Status.FAIL, Status.WARN}]
        if notes:
            lines += ["", "**Why:**"]
            lines += [f"- {ICON[c.status]} `{c.metric}` — {c.message}" for c in notes]
        noise = unproven_gains(cmp, gate)
        if noise:
            lines += ["", "**Looks better, but is not significant:**"]
            lines += [
                f"- ℹ️ `{mc.metric}` {fmt_signed(mc.diff)} — p_holm = {fmt_p(mc.p_adjusted)}; "
                f"at n = {mc.n} only changes of about {fmt(mc.mde)} or more are detectable."
                for mc in noise
            ]
        extra = checks.get("target_errors")
        if extra:
            lines += ["", f"Target errors: {ICON[extra.status]} — {extra.message}"]

    for w in cmp.warnings:
        lines += ["", f"> ⚠️ {w}"]

    # Slices
    tags = sorted({s.tag for mc in cmp.metrics for s in mc.slices})
    if tags:
        lines += [
            "",
            "<details><summary><b>Δ by slice (tag)</b></summary>",
            "",
            "| Tag | n | " + " | ".join(f"`{mc.metric}`" for mc in cmp.metrics) + " |",
            "|---|---:|" + "---:|" * len(cmp.metrics),
        ]
        for tag in tags:
            cells, n_tag = [], 0
            for mc in cmp.metrics:
                s = next((x for x in mc.slices if x.tag == tag), None)
                if s is None:
                    cells.append("–")
                    continue
                n_tag = max(n_tag, s.n)
                good = s.diff if mc.higher_is_better else -s.diff
                # 5 points for bounded metrics, 5 % of the baseline for raw ones (ms, $).
                thr = 0.05 if mc.bounded else 0.05 * max(abs(mc.base_mean), 1e-9)
                mark = " 🔻" if good < -thr else (" 🔺" if good > thr else "")
                cells.append(fmt_signed(s.diff) + mark)
            lines.append(f"| {tag} | {n_tag} | " + " | ".join(cells) + " |")
        lines += ["", "</details>"]

    # Worst cases for failing / warning metrics
    flagged = [
        mc
        for mc in cmp.metrics
        if checks.get(mc.metric) and checks[mc.metric].status in {Status.FAIL, Status.WARN}
    ]
    if flagged:
        by_id = {r.case_id: r for r in cmp.candidate.results}
        lines += ["", "<details><summary><b>Most regressed cases</b></summary>", ""]
        for mc in flagged:
            lines += [
                f"**`{mc.metric}`**",
                "",
                "| Case | Question | Base | Cand | Δ |",
                "|---|---|---:|---:|---:|",
            ]
            for wc in mc.worst_cases:
                q = _excerpt(by_id[wc.case_id].question) if wc.case_id in by_id else ""
                lines.append(
                    f"| `{wc.case_id}` | {q} | {fmt(wc.base)} | {fmt(wc.cand)} | "
                    f"{fmt_signed(wc.diff)} |"
                )
            lines.append("")
        lines.append("</details>")

    lines += [
        "",
        f"<sub>baseline run `{b.run_id}` (target `{b.target_fingerprint}`"
        + (f", commit `{b.git_sha}`" if b.git_sha else "")
        + f") · candidate run `{c.run_id}` (target `{c.target_fingerprint}`"
        + (f", commit `{c.git_sha}`" if c.git_sha else "")
        + f") · sigeval {c.sigeval_version}</sub>",
    ]
    return "\n".join(lines) + "\n"
