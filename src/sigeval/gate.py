"""Quality gate: turn a comparison into a pass/fail decision for CI.

A metric *fails* when either
1. an absolute threshold is violated (``min`` for higher-is-better metrics, ``max``
   otherwise), or
2. it regressed by more than ``max_regression`` **and** the regression is statistically
   significant after Holm correction.

A regression larger than the tolerance that is *not* significant is a ``warn``: the
data cannot tell it apart from noise, and the report states the minimum detectable
effect so the team knows whether to collect more cases. ``strict: true`` turns
warnings into failures.

When the policy names no metric, every *bounded* metric is gated with the default
tolerance; unbounded ones (latency, cost) are reported but gated only when they have
a rule, since a tolerance in score units means nothing in milliseconds.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from sigeval.compare import Comparison, MetricComparison


class Status(str, enum.Enum):
    PASS = "pass"
    IMPROVED = "improved"
    WARN = "warn"
    FAIL = "fail"


class MetricRule(BaseModel):
    model_config = ConfigDict(extra="forbid")
    min: float | None = None
    max: float | None = None
    max_regression: float | None = None


class GatePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    alpha: float = Field(0.05, gt=0, lt=1)
    default_max_regression: float = Field(0.02, ge=0)
    max_error_rate: float = Field(0.05, ge=0, le=1)
    strict: bool = False
    metrics: dict[str, MetricRule] = Field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> GatePolicy:
        data = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
        return cls.model_validate(data.get("gate", data))

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GatePolicy:
        return cls.model_validate(data)


@dataclass(frozen=True)
class Check:
    metric: str
    status: Status
    message: str


@dataclass(frozen=True)
class GateResult:
    checks: tuple[Check, ...]
    strict: bool

    @property
    def passed(self) -> bool:
        bad = {Status.FAIL, Status.WARN} if self.strict else {Status.FAIL}
        return not any(c.status in bad for c in self.checks)

    def by_metric(self) -> dict[str, Check]:
        return {c.metric: c for c in self.checks}


def _check_metric(mc: MetricComparison, rule: MetricRule, policy: GatePolicy) -> Check:
    tol = rule.max_regression if rule.max_regression is not None else policy.default_max_regression
    if rule.min is not None and mc.cand_mean < rule.min:
        return Check(mc.metric, Status.FAIL, f"mean {mc.cand_mean:.3f} < min {rule.min}")
    if rule.max is not None and mc.cand_mean > rule.max:
        return Check(mc.metric, Status.FAIL, f"mean {mc.cand_mean:.3f} > max {rule.max}")

    significant = mc.p_adjusted < policy.alpha
    worse_by = -mc.improvement
    if worse_by > tol and significant:
        return Check(
            mc.metric,
            Status.FAIL,
            f"significant regression of {worse_by:.3f} (> tolerance {tol}), "
            f"p_holm={mc.p_adjusted:.4f}",
        )
    if worse_by > tol:
        return Check(
            mc.metric,
            Status.WARN,
            f"drop of {worse_by:.3f} not significant (p_holm={mc.p_adjusted:.3f}); "
            f"minimum detectable effect at n={mc.n} is {mc.mde:.3f}",
        )
    # Practical significance: an improvement must also exceed the tolerance.
    if significant and mc.improvement > tol:
        return Check(mc.metric, Status.IMPROVED, f"significant improvement of {mc.improvement:.3f}")
    return Check(mc.metric, Status.PASS, "no significant regression")


def evaluate_gate(comparison: Comparison, policy: GatePolicy) -> GateResult:
    checks: list[Check] = []
    # Without per-metric rules, gate the bounded metrics only: an absolute tolerance such
    # as 0.02 is meaningful for a score in [0, 1], not for milliseconds or dollars.
    # Latency and cost are still reported, and gated as soon as they get a rule.
    gated = set(policy.metrics) or {m.metric for m in comparison.metrics if m.bounded}
    for mc in comparison.metrics:
        if mc.metric in gated:
            checks.append(_check_metric(mc, policy.metrics.get(mc.metric, MetricRule()), policy))
    for name in sorted(set(policy.metrics) - {m.metric for m in comparison.metrics}):
        checks.append(Check(name, Status.FAIL, "metric missing from the comparison"))

    err = comparison.candidate.error_rate
    status = Status.FAIL if err > policy.max_error_rate else Status.PASS
    checks.append(
        Check(
            "target_errors", status, f"{err:.1%} of cases errored (max {policy.max_error_rate:.0%})"
        )
    )
    return GateResult(tuple(checks), policy.strict)
