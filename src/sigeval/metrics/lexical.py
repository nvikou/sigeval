"""Reference-based lexical metrics."""

from __future__ import annotations

from collections import Counter

from sigeval.metrics.base import Metric, register
from sigeval.metrics.text import lcs_length, normalize, tokens
from sigeval.types import Case, MetricScore, Prediction


@register
class ExactMatch(Metric):
    name = "exact_match"
    description = "1 if the normalised answer equals the normalised reference."

    async def score(self, case: Case, pred: Prediction) -> MetricScore:
        if case.reference is None:
            return MetricScore(value=None)
        return MetricScore(value=float(normalize(pred.answer) == normalize(case.reference)))


@register
class TokenF1(Metric):
    name = "token_f1"
    description = "SQuAD-style bag-of-tokens F1 against the reference."

    async def score(self, case: Case, pred: Prediction) -> MetricScore:
        if case.reference is None:
            return MetricScore(value=None)
        p, r = tokens(pred.answer), tokens(case.reference)
        if not p or not r:
            return MetricScore(value=float(p == r))
        common = sum((Counter(p) & Counter(r)).values())
        if common == 0:
            return MetricScore(value=0.0, detail={"precision": 0.0, "recall": 0.0})
        precision, recall = common / len(p), common / len(r)
        f1 = 2 * precision * recall / (precision + recall)
        return MetricScore(value=f1, detail={"precision": precision, "recall": recall})


@register
class RougeL(Metric):
    name = "rouge_l"
    description = "ROUGE-L F-measure (longest common subsequence), beta=1."

    async def score(self, case: Case, pred: Prediction) -> MetricScore:
        if case.reference is None:
            return MetricScore(value=None)
        p, r = tokens(pred.answer), tokens(case.reference)
        lcs = lcs_length(p, r)
        if lcs == 0:
            return MetricScore(value=0.0)
        precision, recall = lcs / len(p), lcs / len(r)
        return MetricScore(value=2 * precision * recall / (precision + recall))
