"""Core data model.

Everything that crosses a module boundary is a frozen pydantic model, so runs can be
serialised to JSON, diffed, and reloaded bit-for-bit for later comparison.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Document(_Frozen):
    """A retrievable passage."""

    id: str
    text: str
    title: str | None = None


class Case(_Frozen):
    """One evaluation item.

    ``reference`` and ``relevant_doc_ids`` are optional: a metric that needs a missing
    field returns ``None`` for that case instead of failing, so the same dataset can be
    used by reference-free and reference-based metrics alike.
    """

    id: str
    question: str
    reference: str | None = None
    relevant_doc_ids: tuple[str, ...] = ()
    context: tuple[Document, ...] = ()
    tags: tuple[str, ...] = ()
    metadata: dict[str, Any] = Field(default_factory=dict)

    def fingerprint(self) -> str:
        payload = self.model_dump_json(exclude={"metadata"})
        return hashlib.sha256(payload.encode()).hexdigest()[:16]


class Usage(_Frozen):
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


class Prediction(_Frozen):
    """What the system under test returned for one case."""

    answer: str
    retrieved: tuple[Document, ...] = ()
    citations: tuple[str, ...] = ()
    latency_ms: float = 0.0
    usage: Usage = Usage()
    cost_usd: float = 0.0
    error: str | None = None
    cached: bool = False
    raw: dict[str, Any] = Field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return self.error is None


class MetricScore(_Frozen):
    """A per-case score in [0, 1] (or a raw value for cost/latency style metrics)."""

    value: float | None
    detail: dict[str, Any] = Field(default_factory=dict)


class CaseResult(_Frozen):
    case_id: str
    question: str = ""
    tags: tuple[str, ...]
    prediction: Prediction
    scores: dict[str, MetricScore]


class RunMetadata(_Frozen):
    run_id: str
    name: str
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    sigeval_version: str
    dataset_path: str
    dataset_hash: str
    target: dict[str, Any]
    target_fingerprint: str
    metrics: tuple[str, ...]
    #: metric id -> {"name", "higher_is_better", "bounded"}; lets reports work for
    #: custom metric ids and for metrics not installed where the report is built.
    metric_info: dict[str, dict[str, Any]] = Field(default_factory=dict)
    git_sha: str | None = None
    seed: int = 0


class RunResult(_Frozen):
    metadata: RunMetadata
    results: tuple[CaseResult, ...]

    def scores(self, metric: str) -> dict[str, float]:
        """Per-case values of ``metric``, skipping cases where it is undefined."""
        out: dict[str, float] = {}
        for r in self.results:
            s = r.scores.get(metric)
            if s is not None and s.value is not None:
                out[r.case_id] = s.value
        return out

    @property
    def error_rate(self) -> float:
        if not self.results:
            return 0.0
        return sum(not r.prediction.ok for r in self.results) / len(self.results)

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.model_dump_json(indent=2))

    @classmethod
    def load(cls, path: str) -> RunResult:
        with open(path, encoding="utf-8") as fh:
            return cls.model_validate(json.load(fh))


def stable_hash(obj: Any) -> str:
    """Order-independent hash of a JSON-serialisable object."""
    blob = json.dumps(obj, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(blob.encode()).hexdigest()[:16]
