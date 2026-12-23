"""Self-contained HTML report (no external assets, safe to attach as a CI artifact)."""

from __future__ import annotations

from html import escape

from sigeval.compare import Comparison, MetricComparison
from sigeval.gate import GateResult, Status
from sigeval.report.markdown import fmt, fmt_p, fmt_signed, unproven_gains

_COLORS = {
    Status.PASS: "#2f9e44",
    Status.IMPROVED: "#1971c2",
    Status.WARN: "#e8590c",
    Status.FAIL: "#e03131",
}

_CSS = """
:root{--bg:#0f1115;--panel:#171a21;--line:#2a2f3a;--text:#e6e8ee;--muted:#8b93a7;
--good:#2f9e44;--bad:#e03131;--accent:#4dabf7}
@media (prefers-color-scheme: light){:root{--bg:#f7f8fa;--panel:#fff;--line:#e3e6ec;
--text:#1b1f27;--muted:#5c6578}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);
font:14px/1.5 ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif}
main{max-width:1100px;margin:0 auto;padding:32px 20px 64px}
h1{font-size:22px;margin:0 0 4px}h2{font-size:16px;margin:32px 0 12px}
.muted{color:var(--muted)}.mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.verdict{display:inline-block;padding:6px 14px;border-radius:999px;font-weight:700;
color:#fff;margin:16px 0}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px}
.card b{display:block;font-size:20px}
table{width:100%;border-collapse:collapse;background:var(--panel);border-radius:12px;
overflow:hidden;border:1px solid var(--line)}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;
white-space:nowrap}th{color:var(--muted);font-weight:600;font-size:12px;
text-transform:uppercase;letter-spacing:.03em}td:first-child,th:first-child{text-align:left}
td.q{white-space:normal;text-align:left;max-width:420px}
.pill{padding:2px 8px;border-radius:999px;color:#fff;font-size:12px;font-weight:600}
svg text{fill:var(--text);font-size:12px}svg .axis{stroke:var(--line)}
svg .zero{stroke:var(--muted);stroke-dasharray:3 3}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px}
footer{margin-top:40px;font-size:12px}
"""


def _forest(cmp: Comparison, statuses: dict[str, Status], tolerance: float) -> str:
    """Forest plot of *improvement* (positive = better) for bounded metrics."""
    rows = [m for m in cmp.metrics if m.bounded]
    if not rows:
        return ""
    lo = min(*(_imp_ci(m)[0] for m in rows), -tolerance) - 0.02
    hi = max(*(_imp_ci(m)[1] for m in rows), tolerance) + 0.02
    span = max(abs(lo), abs(hi))
    lo, hi = -span, span
    w, left, right, row_h, top = 860, 170, 40, 30, 28
    h = top + row_h * len(rows) + 30
    plot_w = w - left - right

    def x(v: float) -> float:
        return left + (v - lo) / (hi - lo) * plot_w

    parts = [
        f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" '
        'aria-label="Forest plot of metric changes">'
    ]
    parts.append(
        f'<rect x="{x(-tolerance):.1f}" y="{top - 10}" width="{x(tolerance) - x(-tolerance):.1f}" '
        f'height="{row_h * len(rows) + 4}" fill="#868e96" opacity="0.12"/>'
    )
    parts.append(
        f'<line class="zero" x1="{x(0):.1f}" x2="{x(0):.1f}" y1="{top - 12}" y2="{h - 26}"/>'
    )
    for i, m in enumerate(rows):
        y = top + i * row_h + 6
        a, b = _imp_ci(m)
        st = statuses.get(m.metric)
        color = _COLORS[st] if st else "#868e96"  # grey = not gated
        parts.append(
            f'<text x="{left - 12}" y="{y + 4}" text-anchor="end" '
            f'class="mono">{escape(m.metric)}</text>'
        )
        parts.append(
            f'<line x1="{x(a):.1f}" x2="{x(b):.1f}" y1="{y}" y2="{y}" '
            f'stroke="{color}" stroke-width="3" stroke-linecap="round"/>'
        )
        parts.append(f'<circle cx="{x(m.improvement):.1f}" cy="{y}" r="6" fill="{color}"/>')
    for v in (lo, lo / 2, 0.0, hi / 2, hi):
        parts.append(
            f'<text x="{x(v):.1f}" y="{h - 8}" text-anchor="middle" class="muted">{v:+.2f}</text>'
        )
    parts.append(
        f'<text x="{x(0):.1f}" y="12" text-anchor="middle" class="muted">± tolerance</text>'
    )
    parts.append("</svg>")
    return "".join(parts)


def _imp_ci(m: MetricComparison) -> tuple[float, float]:
    ci = m.diff_ci
    return (ci.low, ci.high) if m.higher_is_better else (-ci.high, -ci.low)


def comparison_html(cmp: Comparison, gate: GateResult | None, tolerance: float = 0.02) -> str:
    statuses = {c.metric: c.status for c in gate.checks} if gate else {}
    b, c = cmp.baseline.metadata, cmp.candidate.metadata
    n = max((m.n for m in cmp.metrics), default=0)

    if gate is None:
        verdict = ""
    else:
        color = "var(--good)" if gate.passed else "var(--bad)"
        verdict = (
            f'<div class="verdict" style="background:{color}">'
            f"{'PASS' if gate.passed else 'FAIL'}</div>"
        )

    cards = [
        ("Paired cases", str(n)),
        ("Baseline error rate", f"{cmp.baseline.error_rate:.1%}"),
        ("Candidate error rate", f"{cmp.candidate.error_rate:.1%}"),
        ("Significance", f"α = {cmp.alpha} · Holm"),
    ]
    card_html = "".join(
        f'<div class="card"><span class="muted">{escape(k)}</span><b>{escape(v)}</b></div>'
        for k, v in cards
    )

    rows = []
    for m in cmp.metrics:
        st = statuses.get(m.metric)
        pill = (
            f'<span class="pill" style="background:{_COLORS[st]}">{st.value}</span>' if st else "–"
        )
        ci = m.diff_ci
        rows.append(
            f'<tr><td class="mono">{escape(m.metric)} {"↑" if m.higher_is_better else "↓"}</td>'
            f"<td>{fmt(m.base_mean)}</td><td>{fmt(m.cand_mean)}</td>"
            f"<td><b>{fmt_signed(ci.estimate)}</b> "
            f'<span class="muted">[{fmt_signed(ci.low)}, {fmt_signed(ci.high)}]</span></td>'
            f"<td>{fmt_p(m.p_adjusted)}</td><td>{m.effect_size:+.2f}</td><td>{fmt(m.mde)}</td>"
            f"<td>{pill}</td></tr>"
        )

    reasons = ""
    if gate:
        bad = [k for k in gate.checks if k.status in {Status.FAIL, Status.WARN}]
        if bad:
            items = "".join(
                f'<li><span class="pill" style="background:{_COLORS[k.status]}">'
                f'{k.status.value}</span> <span class="mono">{escape(k.metric)}</span> — '
                f"{escape(k.message)}</li>"
                for k in bad
            )
            reasons = f"<h2>Why</h2><ul>{items}</ul>"
        noise = unproven_gains(cmp, gate)
        if noise:
            items = "".join(
                f'<li><span class="mono">{escape(m.metric)}</span> {fmt_signed(m.diff)} — '
                f"p_holm = {fmt_p(m.p_adjusted)}; at n = {m.n} only changes of about "
                f"{fmt(m.mde)} or more are detectable.</li>"
                for m in noise
            )
            reasons += f"<h2>Looks better, but is not significant</h2><ul>{items}</ul>"

    tags = sorted({s.tag for m in cmp.metrics for s in m.slices})
    slice_html = ""
    if tags:
        head = "".join(f'<th class="mono">{escape(m.metric)}</th>' for m in cmp.metrics)
        body = []
        for tag in tags:
            cells = []
            for m in cmp.metrics:
                s = next((x for x in m.slices if x.tag == tag), None)
                if s is None:
                    cells.append("<td>–</td>")
                    continue
                good = s.diff if m.higher_is_better else -s.diff
                scale = 1.0 if m.bounded else max(abs(m.base_mean), 1.0)
                alpha = min(abs(good) / scale / 0.3, 1) * 0.55
                rgb = "47,158,68" if good > 0 else "224,49,49"
                cells.append(
                    f'<td style="background:rgba({rgb},{alpha:.2f})">{fmt_signed(s.diff)}</td>'
                )
            n_tag = max(s.n for m in cmp.metrics for s in m.slices if s.tag == tag)
            body.append(
                f"<tr><td>{escape(tag)} <span class='muted'>n={n_tag}</span></td>"
                + "".join(cells)
                + "</tr>"
            )
        slice_html = (
            f"<h2>Δ by slice</h2><table><tr><th>Tag</th>{head}</tr>" + "".join(body) + "</table>"
        )

    by_id = {r.case_id: r for r in cmp.candidate.results}
    flagged = [m for m in cmp.metrics if statuses.get(m.metric) in {Status.FAIL, Status.WARN}]
    worst_html = ""
    for m in flagged:
        trs = "".join(
            f'<tr><td class="mono">{escape(w.case_id)}</td>'
            f'<td class="q">{escape(by_id[w.case_id].question if w.case_id in by_id else "")}</td>'
            f"<td>{fmt(w.base)}</td><td>{fmt(w.cand)}</td><td>{fmt_signed(w.diff)}</td></tr>"
            for w in m.worst_cases
        )
        worst_html += (
            f'<h2>Most regressed cases · <span class="mono">{escape(m.metric)}</span>'
            f"</h2><table><tr><th>Case</th><th>Question</th><th>Base</th>"
            f"<th>Cand</th><th>Δ</th></tr>{trs}</table>"
        )

    warn_html = "".join(f"<p>⚠️ {escape(w)}</p>" for w in cmp.warnings)
    forest = _forest(cmp, statuses, tolerance)
    forest_html = (
        (
            f"<h2>Improvement with {int((1 - cmp.alpha) * 100)}% CI "
            f'<span class="muted">(right = better, grey band = tolerance)</span></h2>'
            f'<div class="panel">{forest}</div>'
        )
        if forest
        else ""
    )

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>sigeval · {escape(b.name)} → {escape(c.name)}</title><style>{_CSS}</style></head>
<body><main>
<h1>sigeval report</h1>
<div class="muted"><span class="mono">{escape(b.name)}</span> → <span class="mono">
{escape(c.name)}</span> · dataset <span class="mono">{escape(c.dataset_hash)}</span></div>
{verdict}
<div class="cards">{card_html}</div>
{warn_html}
{forest_html}
<h2>Metrics</h2>
<table><tr><th>Metric</th><th>Baseline</th><th>Candidate</th><th>Δ [CI]</th>
<th>p (Holm)</th><th>d_z</th><th>MDE</th><th>Status</th></tr>{"".join(rows)}</table>
{reasons}
{slice_html}
{worst_html}
<footer class="muted">baseline run <span class="mono">{escape(b.run_id)}</span>
(target {escape(b.target_fingerprint)}) · candidate run <span class="mono">
{escape(c.run_id)}</span> (target {escape(c.target_fingerprint)}) ·
sigeval {escape(c.sigeval_version)} · paired sign-flip permutation test, BCa bootstrap,
Holm–Bonferroni correction.</footer>
</main></body></html>
"""
