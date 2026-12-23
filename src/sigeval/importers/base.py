"""Shared machinery for turning another tool's results into a sigeval run.

Each importer parses its tool's output into :class:`ExternalSystem` objects (one per
model / prompt / provider found in the file). :func:`build_run` then applies the rules
that make two imported runs comparable:

* **stable case ids** — derived from the case *content* by default, so a baseline and a
  candidate exported months apart, or with tests in a different order, still pair up;
* **errors are excluded, never scored** — a case the system failed on has no scores and
  counts towards the error rate, exactly like a failed call in ``sigeval run``;
* **explicit metric metadata** — direction and boundedness travel with the run, so
  reports and gates work without the original tool installed.
"""

from __future__ import annotations

import json
import math
import re
import unicodedata
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from sigeval import __version__
from sigeval.runner import _git_sha
from sigeval.types import (
    CaseResult,
    MetricScore,
    Prediction,
    RunMetadata,
    RunResult,
    Usage,
    stable_hash,
)

CaseIdStrategy = Literal["auto", "input", "name", "index"]
LATENCY = "latency_ms"
COST = "cost_usd"


class ImportFormatError(ValueError):
    """The file is not in the expected format, or the options do not fit it."""


@dataclass(frozen=True)
class ImportOptions:
    """Options shared by every importer (each one ignores what does not apply)."""

    case_id: CaseIdStrategy = "auto"
    tag_fields: tuple[str, ...] = ()
    lower_is_better: tuple[str, ...] = ()
    metrics: tuple[str, ...] = ()
    id_column: str | None = None
    question_column: str | None = None
    answer_column: str | None = None


@dataclass
class MetricSpec:
    id: str
    name: str
    higher_is_better: bool = True
    bounded: bool | None = None


@dataclass
class ExternalCase:
    """One evaluated item, as read from the other tool."""

    key: Any
    label: str
    index: int
    name: str | None = None
    question: str = ""
    answer: str = ""
    tags: tuple[str, ...] = ()
    scores: dict[str, float | None] = field(default_factory=dict)
    latency_ms: float | None = None
    cost_usd: float | None = None
    usage: Usage = field(default_factory=Usage)
    error: str | None = None
    cached: bool = False
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExternalSystem:
    """All the cases one system (model, prompt or provider) produced in the file."""

    name: str
    tool: str
    target: dict[str, Any]
    cases: list[ExternalCase]
    metrics: list[MetricSpec]
    default_case_id: Literal["input", "name"] = "input"
    aliases: tuple[str, ...] = ()
    created_at: datetime | None = None
    notes: list[str] = field(default_factory=list)

    def matches(self, wanted: str) -> bool:
        w = wanted.strip().casefold()
        return any(w == a.casefold() for a in (self.name, *self.aliases) if a)


def slugify(text: str, max_len: int = 32) -> str:
    """ASCII, lowercase, hyphen-separated, cut on a word boundary."""
    ascii_text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")
    if len(slug) <= max_len:
        return slug
    cut = slug[:max_len]
    return cut.rsplit("-", 1)[0] if "-" in cut else cut


def metric_slug(name: str) -> str:
    """``"Answer Relevancy"`` -> ``"answer_relevancy"``; ids are used in gate policies."""
    ascii_text = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
    slug = re.sub(r"[^a-z0-9]+", "_", ascii_text.lower()).strip("_")
    return slug or "metric"


class MetricIds:
    """Assigns unique, readable metric ids in order of first appearance."""

    def __init__(self, reserved: Iterable[str] = ()) -> None:
        self._by_name: dict[str, str] = {}
        self._taken = set(reserved)
        self.specs: list[MetricSpec] = []

    def get(self, name: str, higher_is_better: bool = True, bounded: bool | None = None) -> str:
        if name in self._by_name:
            return self._by_name[name]
        base = metric_slug(name)
        mid, n = base, 2
        while mid in self._taken:
            mid, n = f"{base}_{n}", n + 1
        self._taken.add(mid)
        self._by_name[name] = mid
        self.specs.append(MetricSpec(mid, name, higher_is_better, bounded))
        return mid


def as_float(value: Any) -> float | None:
    """Numbers and booleans to float; missing, non-numeric and non-finite values to None."""
    if value is None or isinstance(value, (dict, list, tuple)):
        return None
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, str):
        text = value.strip().lower()
        if text in {"true", "yes"}:
            return 1.0
        if text in {"false", "no"}:
            return 0.0
        try:
            value = float(text)
        except ValueError:
            return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def as_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def tags_from(source: Mapping[str, Any], fields: Sequence[str]) -> list[str]:
    out: list[str] = []
    for f in fields:
        value = source.get(f)
        values = value if isinstance(value, (list, tuple)) else [value]
        out.extend(str(v) for v in values if v not in (None, ""))
    return out


def parse_timestamp(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value:
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def _case_ids(system: ExternalSystem, strategy: CaseIdStrategy) -> tuple[list[str], list[str]]:
    chosen = system.default_case_id if strategy == "auto" else strategy
    notes: list[str] = []
    if chosen == "name" and any(not c.name for c in system.cases):
        if strategy == "name":
            raise ImportFormatError(
                f"{system.name}: some cases have no name; use --case-id input or index."
            )
        chosen = "input"
    width = len(str(max((c.index for c in system.cases), default=0)))
    raw_ids: list[str] = []
    for c in system.cases:
        if chosen == "name":
            raw_ids.append(str(c.name))
        elif chosen == "index":
            raw_ids.append(f"{c.index:0{width}d}")
        else:
            slug = slugify(c.label) or "case"
            raw_ids.append(f"{slug}-{stable_hash(c.key)[:6]}")
    seen: dict[str, int] = {}
    ids: list[str] = []
    for rid in raw_ids:
        seen[rid] = seen.get(rid, 0) + 1
        ids.append(rid if seen[rid] == 1 else f"{rid}~{seen[rid]}")
    dupes = sum(n - 1 for n in seen.values() if n > 1)
    if dupes:
        notes.append(
            f"{dupes} case(s) share their {chosen} with an earlier one and were numbered "
            f"in order of appearance (id~2, id~3…): keep that order stable between runs."
        )
    return ids, notes


def _apply_overrides(specs: list[MetricSpec], options: ImportOptions) -> list[MetricSpec]:
    lower = {x.casefold() for x in options.lower_is_better}
    specs = [replace(s) for s in specs]
    for s in specs:
        if s.id.casefold() in lower or s.name.casefold() in lower:
            s.higher_is_better = False
    if options.metrics:
        wanted = [m.casefold() for m in options.metrics]
        known = {s.id.casefold() for s in specs} | {s.name.casefold() for s in specs}
        unknown = [m for m in options.metrics if m.casefold() not in known]
        if unknown:
            available = ", ".join(s.id for s in specs)
            raise ImportFormatError(f"unknown metric(s) {unknown}; available: {available}")
        specs = [s for s in specs if s.id.casefold() in wanted or s.name.casefold() in wanted]
    return specs


def build_run(
    system: ExternalSystem,
    source: Path,
    options: ImportOptions = ImportOptions(),
    name: str | None = None,
) -> tuple[RunResult, list[str]]:
    """Convert one external system into a sigeval run; returns the run and notes."""
    if not system.cases:
        raise ImportFormatError(f"{system.name}: no test cases found in {source}")
    ids, notes = _case_ids(system, options.case_id)
    notes = [*system.notes, *notes]

    specs = list(system.metrics)
    if any(c.latency_ms is not None for c in system.cases):
        specs.append(MetricSpec(LATENCY, "Latency (ms)", higher_is_better=False, bounded=False))
    if any(c.cost_usd is not None for c in system.cases):
        specs.append(MetricSpec(COST, "Cost (USD)", higher_is_better=False, bounded=False))
    specs = _apply_overrides(specs, options)
    if not specs:
        raise ImportFormatError(f"{system.name}: no numeric metric found in {source}")

    results: list[CaseResult] = []
    values: dict[str, list[float]] = {s.id: [] for s in specs}
    for cid, c in zip(ids, system.cases, strict=True):
        scores: dict[str, MetricScore] = {}
        for s in specs:
            if s.id == LATENCY:
                v = None if c.cached else c.latency_ms
            elif s.id == COST:
                v = c.cost_usd
            else:
                v = c.scores.get(s.id)
            v = None if c.error is not None else as_float(v)
            if v is not None:
                values[s.id].append(v)
            scores[s.id] = MetricScore(value=v)
        results.append(
            CaseResult(
                case_id=cid,
                question=c.question[:500],
                tags=tuple(dict.fromkeys(c.tags)),
                prediction=Prediction(
                    answer=c.answer,
                    latency_ms=c.latency_ms or 0.0,
                    usage=c.usage,
                    cost_usd=c.cost_usd or 0.0,
                    error=c.error,
                    cached=c.cached,
                    raw=c.raw,
                ),
                scores=scores,
            )
        )

    info: dict[str, dict[str, Any]] = {}
    for s in specs:
        vals = values[s.id]
        bounded = s.bounded if s.bounded is not None else all(0.0 <= v <= 1.0 for v in vals)
        info[s.id] = {
            "name": s.name,
            "higher_is_better": s.higher_is_better,
            "bounded": bounded,
            "source": system.tool,
        }
        if not vals:
            notes.append(f"metric {s.id!r} has no value in any case.")

    errored = sum(c.error is not None for c in system.cases)
    if errored:
        notes.append(
            f"{errored} of {len(system.cases)} cases errored: they are excluded from the "
            "statistics and count towards the error rate."
        )

    target = {"kind": f"import:{system.tool}", **system.target}
    meta = RunMetadata(
        run_id=uuid.uuid4().hex[:12],
        name=name or system.name,
        created_at=system.created_at or datetime.now().astimezone(),
        sigeval_version=__version__,
        dataset_path=str(source),
        dataset_hash=stable_hash(
            sorted(zip(ids, (as_text(c.key) for c in system.cases), strict=True))
        ),
        target=target,
        target_fingerprint=stable_hash(system.target),
        metrics=tuple(s.id for s in specs),
        metric_info=info,
        git_sha=_git_sha(),
    )
    return RunResult(metadata=meta, results=tuple(results)), notes
