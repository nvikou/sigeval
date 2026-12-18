"""Retrieval metrics computed from ``Prediction.retrieved`` order."""

from __future__ import annotations

import math

from sigeval.metrics.base import Metric, register
from sigeval.types import Case, MetricScore, Prediction


def _ranked_ids(pred: Prediction) -> list[str]:
    return [d.id for d in pred.retrieved]


@register
class RecallAtK(Metric):
    name = "recall_at_k"
    id_params = ("k",)
    description = "Share of relevant passages found in the top-k retrieved."

    def __init__(self, k: int = 5) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        super().__init__(k=k)
        self.k = k

    async def score(self, case: Case, pred: Prediction) -> MetricScore:
        if not case.relevant_doc_ids:
            return MetricScore(value=None)
        top = set(_ranked_ids(pred)[: self.k])
        rel = case.relevant_doc_ids
        return MetricScore(value=sum(r in top for r in rel) / len(rel))


@register
class MRR(Metric):
    name = "mrr"
    description = "Reciprocal rank of the first relevant passage."

    async def score(self, case: Case, pred: Prediction) -> MetricScore:
        if not case.relevant_doc_ids:
            return MetricScore(value=None)
        rel = set(case.relevant_doc_ids)
        for rank, doc_id in enumerate(_ranked_ids(pred), start=1):
            if doc_id in rel:
                return MetricScore(value=1 / rank, detail={"rank": rank})
        return MetricScore(value=0.0)


@register
class NDCGAtK(Metric):
    name = "ndcg_at_k"
    id_params = ("k",)
    description = "Binary-relevance nDCG@k."

    def __init__(self, k: int = 5) -> None:
        if k < 1:
            raise ValueError("k must be >= 1")
        super().__init__(k=k)
        self.k = k

    async def score(self, case: Case, pred: Prediction) -> MetricScore:
        if not case.relevant_doc_ids:
            return MetricScore(value=None)
        rel = set(case.relevant_doc_ids)
        dcg = sum(
            1 / math.log2(i + 2) for i, d in enumerate(_ranked_ids(pred)[: self.k]) if d in rel
        )
        ideal = sum(1 / math.log2(i + 2) for i in range(min(len(rel), self.k)))
        return MetricScore(value=dcg / ideal)
