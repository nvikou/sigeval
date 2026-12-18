"""Operational metrics: latency, cost, error rate (lower is better)."""

from __future__ import annotations

from sigeval.metrics.base import Metric, register
from sigeval.types import Case, MetricScore, Prediction


@register
class LatencyMs(Metric):
    name = "latency_ms"
    higher_is_better = False
    bounded = False
    description = "End-to-end latency of the target in milliseconds (cache hits excluded)."

    async def score(self, case: Case, pred: Prediction) -> MetricScore:
        if pred.cached or not pred.ok:
            return MetricScore(value=None)
        return MetricScore(value=pred.latency_ms)


@register
class CostUsd(Metric):
    name = "cost_usd"
    higher_is_better = False
    bounded = False
    description = "Cost of the call in USD, from token usage and configured prices."

    async def score(self, case: Case, pred: Prediction) -> MetricScore:
        return MetricScore(value=pred.cost_usd if pred.ok else None)


@register
class ErrorRate(Metric):
    name = "error_rate"
    higher_is_better = False
    description = "1 if the target failed on this case after retries."

    async def score(self, case: Case, pred: Prediction) -> MetricScore:
        return MetricScore(value=0.0 if pred.ok else 1.0)
