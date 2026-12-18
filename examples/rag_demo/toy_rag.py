"""A small, dependency-free extractive RAG system used as the demo system under test.

Pipeline: BM25 retrieval over ``corpus.jsonl`` -> sentence scoring with IDF-weighted
overlap -> answer = best sentence(s), each followed by a citation ``[doc_id]``.

Every knob is a parameter so that the demo can show sigeval catching a regression
introduced by a "harmless" configuration change.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections import Counter
from functools import lru_cache
from pathlib import Path

from sigeval.types import Case, Document, Prediction

CORPUS = Path(__file__).with_name("corpus.jsonl")
_WORD = re.compile(r"[a-z0-9]+")
_SENT = re.compile(r"(?<=[.!?])\s+")
_STOP = frozenset(
    [
        "a",
        "an",
        "the",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "with",
        "by",
        "from",
        "at",
        "as",
        "is",
        "are",
        "was",
        "were",
        "be",
        "it",
        "its",
        "this",
        "that",
        "what",
        "which",
        "who",
        "how",
        "why",
        "when",
        "does",
        "do",
        "did",
    ]
)


def _stem(tok: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(tok) > len(suffix) + 3 and tok.endswith(suffix):
            return tok[: -len(suffix)]
    return tok


def _terms(text: str, stem: bool) -> list[str]:
    toks = [t for t in _WORD.findall(text.lower()) if t not in _STOP]
    return [_stem(t) for t in toks] if stem else toks


@lru_cache(maxsize=1)
def _docs() -> tuple[Document, ...]:
    with CORPUS.open(encoding="utf-8") as fh:
        return tuple(Document(**json.loads(line)) for line in fh if line.strip())


class BM25:
    def __init__(self, docs: tuple[Document, ...], k1: float, b: float, stem: bool) -> None:
        self.docs, self.k1, self.b, self.stem = docs, k1, b, stem
        self.tfs = [Counter(_terms(f"{d.title} {d.text}", stem)) for d in docs]
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avgdl = sum(self.lengths) / len(self.lengths)
        df: Counter[str] = Counter()
        for tf in self.tfs:
            df.update(tf.keys())
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def search(self, query: str, k: int) -> list[tuple[Document, float]]:
        q = _terms(query, self.stem)
        scored = []
        for doc, tf, dl in zip(self.docs, self.tfs, self.lengths, strict=True):
            s = 0.0
            for t in q:
                if t in tf:
                    f = tf[t]
                    norm = self.k1 * (1 - self.b + self.b * dl / self.avgdl)
                    s += self.idf[t] * f * (self.k1 + 1) / (f + norm)
            scored.append((doc, s))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


@lru_cache(maxsize=8)
def _index(k1: float, b: float, stem: bool) -> BM25:
    return BM25(_docs(), k1, b, stem)


def answer(
    case: Case,
    top_k: int = 3,
    k1: float = 1.5,
    b: float = 0.75,
    stem: bool = True,
    n_sentences: int = 1,
    simulated_latency_ms: float = 0.0,
) -> Prediction:
    start = time.perf_counter()
    index = _index(k1, b, stem)
    hits = index.search(case.question, top_k)
    q_terms = set(_terms(case.question, stem))

    candidates: list[tuple[float, str, str]] = []
    for rank, (doc, doc_score) in enumerate(hits):
        for sent in _SENT.split(doc.text):
            overlap = sum(index.idf.get(t, 0.0) for t in q_terms & set(_terms(sent, stem)))
            # Small prior for higher-ranked documents breaks ties sensibly.
            candidates.append((overlap + 0.1 * doc_score / (rank + 1), sent, doc.id))
    candidates.sort(key=lambda x: -x[0])
    chosen = candidates[:n_sentences]
    text = " ".join(f"{s} [{d}]" for _, s, d in chosen) if chosen else "I don't know."

    if simulated_latency_ms:
        # Deterministic per-case jitter so latency comparisons are reproducible.
        h = int(hashlib.sha256(case.id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
        time.sleep(simulated_latency_ms * (0.6 + 0.8 * h) / 1000)

    return Prediction(
        answer=text,
        retrieved=tuple(d for d, _ in hits),
        citations=tuple(dict.fromkeys(d for _, _, d in chosen)),
        latency_ms=(time.perf_counter() - start) * 1000,
    )
