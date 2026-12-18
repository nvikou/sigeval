"""Summaries of a single run and paired comparisons between two runs."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np

from sigeval import stats
from sigeval.metrics.base import available
from sigeval.types import RunResult


def _info(run: RunResult, metric_id: str, key: str, default: bool) -> bool:
    info = run.metadata.metric_info.get(metric_id)
    if info is not None and key in info:
        return bool(info[key])
    cls = available().get(metric_id.split("@", 1)[0])
    return default if cls is None else bool(getattr(cls, key))


def metric_direction(run: RunResult, metric_id: str) -> bool:
    """``True`` when higher is better (custom metrics without metadata default to True)."""
    return _info(run, metric_id, "higher_is_better", True)


def metric_bounded(run: RunResult, metric_id: str) -> bool:
    return _info(run, metric_id, "bounded", True)


@dataclass(frozen=True)
class MetricSummary:
    metric: str
    n: int
    mean: float
    ci: stats.Interval
    higher_is_better: bool


@dataclass(frozen=True)
class SliceDiff:
    tag: str
    n: int
    diff: float
    ci: stats.Interval | None


@dataclass(frozen=True)
class CaseDelta:
    case_id: str
    base: float
    cand: float

    @property
    def diff(self) -> float:
        return self.cand - self.base


@dataclass(frozen=True)
class MetricComparison:
    metric: str
    higher_is_better: bool
    bounded: bool
    n: int
    base_mean: float
    cand_mean: float
    diff_ci: stats.Interval
    p_value: float
    p_adjusted: float
    effect_size: float
    mde: float
    slices: tuple[SliceDiff, ...] = ()
    worst_cases: tuple[CaseDelta, ...] = ()

    @property
    def diff(self) -> float:
        return self.diff_ci.estimate

    @property
    def improvement(self) -> float:
        """Signed change where positive always means *better*."""
        return self.diff if self.higher_is_better else -self.diff


@dataclass(frozen=True)
class Comparison:
    baseline: RunResult
    candidate: RunResult
    metrics: tuple[MetricComparison, ...]
    alpha: float
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def get(self, metric: str) -> MetricComparison | None:
        return next((m for m in self.metrics if m.metric == metric), None)


def summarize(
    run: RunResult, level: float = 0.95, n_resamples: int = 10_000, seed: int = 0
) -> list[MetricSummary]:
    out = []
    for metric in run.metadata.metrics:
        vals = list(run.scores(metric).values())
        if not vals:
            continue
        ci = stats.bootstrap_ci(vals, level=level, n_resamples=n_resamples, seed=seed)
        out.append(MetricSummary(metric, len(vals), ci.estimate, ci, metric_direction(run, metric)))
    return out


def _slices(
    base: RunResult, cand: RunResult, metric: str, ids: Sequence[str], seed: int
) -> tuple[SliceDiff, ...]:
    tags_by_id = {r.case_id: r.tags for r in cand.results}
    b, c = base.scores(metric), cand.scores(metric)
    by_tag: dict[str, list[float]] = {}
    for cid in ids:
        for t in tags_by_id.get(cid, ()):
            by_tag.setdefault(t, []).append(c[cid] - b[cid])
    out = []
    for tag, d in sorted(by_tag.items()):
        ci = stats.bootstrap_ci(d, n_resamples=4_000, seed=seed) if len(d) >= 5 else None
        out.append(SliceDiff(tag, len(d), float(np.mean(d)), ci))
    return tuple(out)


def compare(
    baseline: RunResult,
    candidate: RunResult,
    metrics: Sequence[str] | None = None,
    alpha: float = 0.05,
    n_resamples: int = 10_000,
    seed: int = 0,
    worst_k: int = 5,
) -> Comparison:
    """Paired comparison on the intersection of case ids, per metric."""
    warnings: list[str] = []
    bm, cm = baseline.metadata, candidate.metadata
    if bm.dataset_hash != cm.dataset_hash:
        warnings.append(
            "baseline and candidate were run on different dataset versions "
            f"({bm.dataset_hash} vs {cm.dataset_hash}); comparing shared case ids only."
        )
    names = list(metrics) if metrics else [m for m in cm.metrics if m in bm.metrics]
    missing = [m for m in names if m not in bm.metrics or m not in cm.metrics]
    if missing:
        raise ValueError(f"metrics missing from one of the runs: {missing}")

    rows: list[MetricComparison] = []
    raw_p: list[float] = []
    for metric in names:
        b, c = baseline.scores(metric), candidate.scores(metric)
        ids = sorted(set(b) & set(c))
        if len(ids) < 2:
            warnings.append(f"{metric}: fewer than 2 paired cases, skipped.")
            continue
        d = np.array([c[i] - b[i] for i in ids])
        ci = stats.bootstrap_ci(d, level=1 - alpha, n_resamples=n_resamples, seed=seed)
        p = stats.sign_flip_test(d, n_resamples=n_resamples * 2, seed=seed)
        sd = float(d.std(ddof=1))
        higher = metric_direction(candidate, metric)
        worst = sorted(
            (CaseDelta(i, b[i], c[i]) for i in ids),
            key=lambda x: x.diff if higher else -x.diff,
        )[:worst_k]
        rows.append(
            MetricComparison(
                metric=metric,
                higher_is_better=higher,
                bounded=metric_bounded(candidate, metric),
                n=len(ids),
                base_mean=float(np.mean([b[i] for i in ids])),
                cand_mean=float(np.mean([c[i] for i in ids])),
                diff_ci=ci,
                p_value=p,
                p_adjusted=p,  # replaced below
                effect_size=stats.cohens_dz(d),
                mde=stats.minimum_detectable_effect(sd, len(ids), alpha),
                slices=_slices(baseline, candidate, metric, ids, seed),
                worst_cases=tuple(w for w in worst if w.diff != 0),
            )
        )
        raw_p.append(p)

    adjusted = stats.holm(raw_p)
    final = tuple(replace(row, p_adjusted=p_adj) for row, p_adj in zip(rows, adjusted, strict=True))
    return Comparison(baseline, candidate, final, alpha, tuple(warnings))
