"""Reference-free RAG metrics: groundedness and citation quality.

``groundedness`` is a *lexical* proxy for faithfulness: an answer sentence counts as
supported when enough of its content words appear in a single retrieved passage. It is
cheap, deterministic and catches gross hallucination; use ``llm_judge`` with the
faithfulness rubric for paraphrase-heavy systems.
"""

from __future__ import annotations

from sigeval.metrics.base import Metric, register
from sigeval.metrics.text import content_tokens, extract_citations, sentences
from sigeval.types import Case, MetricScore, Prediction


def _cited(pred: Prediction) -> list[str]:
    return list(pred.citations) or extract_citations(pred.answer)


@register
class Groundedness(Metric):
    name = "groundedness"
    id_params = ("threshold",)
    description = "Share of answer sentences lexically supported by one retrieved passage."

    def __init__(self, threshold: float = 0.6) -> None:
        if not 0 < threshold <= 1:
            raise ValueError("threshold must be in (0, 1]")
        super().__init__(threshold=threshold)
        self.threshold = threshold

    async def score(self, case: Case, pred: Prediction) -> MetricScore:
        passages = pred.retrieved or case.context
        if not passages:
            return MetricScore(value=None)
        sents = [s for s in sentences(pred.answer) if content_tokens(s)]
        if not sents:
            return MetricScore(value=None)
        vocab = [set(content_tokens(d.text)) for d in passages]
        unsupported: list[str] = []
        for s in sents:
            toks = set(content_tokens(s))
            best = max(len(toks & v) / len(toks) for v in vocab)
            if best < self.threshold:
                unsupported.append(s)
        value = 1 - len(unsupported) / len(sents)
        return MetricScore(value=value, detail={"unsupported": unsupported[:3]})


@register
class CitationPrecision(Metric):
    name = "citation_precision"
    description = "Share of cited passage ids that are relevant (needs relevant_doc_ids)."

    async def score(self, case: Case, pred: Prediction) -> MetricScore:
        cited = _cited(pred)
        if not case.relevant_doc_ids or not cited:
            # Citing nothing is a recall problem, not a precision one.
            return MetricScore(value=None)
        rel = set(case.relevant_doc_ids)
        return MetricScore(value=sum(c in rel for c in cited) / len(cited))


@register
class CitationRecall(Metric):
    name = "citation_recall"
    description = "Share of relevant passage ids that the answer cites."

    async def score(self, case: Case, pred: Prediction) -> MetricScore:
        if not case.relevant_doc_ids:
            return MetricScore(value=None)
        cited = set(_cited(pred))
        rel = case.relevant_doc_ids
        return MetricScore(value=sum(r in cited for r in rel) / len(rel))
