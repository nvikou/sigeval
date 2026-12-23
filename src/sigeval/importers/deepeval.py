"""DeepEval: a test run saved as JSON.

Accepted files:

* ``test_run_<timestamp>.json`` written to ``DEEPEVAL_RESULTS_FOLDER`` by ``evaluate()``
  or ``deepeval test run`` (older versions wrote the same content without extension);
* ``.deepeval/.latest_test_run.json`` and ``.deepeval/.latest_run_full.json``;
* the results folder itself, in which case its most recent ``test_run_*`` file is used.

Per case it imports every metric of ``metricsData`` (``Answer Relevancy`` becomes
``answer_relevancy``), ``pass_rate`` (the test case's overall success), and
``latency_ms`` / ``cost_usd`` when ``completion_time`` / ``token_cost`` were set.

**Direction** is read from the data: DeepEval marks a case as successful when
``score >= threshold`` for most metrics but ``score <= threshold`` for metrics such as
Bias, Toxicity or Hallucination. A metric evaluation that raised an error is excluded
for that case only — the system's answer itself was fine.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from sigeval.importers.base import (
    ExternalCase,
    ExternalSystem,
    ImportFormatError,
    ImportOptions,
    MetricIds,
    MetricSpec,
    as_float,
    as_text,
    tags_from,
)
from sigeval.types import Usage

TOOL = "deepeval"
PASS = "pass_rate"
#: Used only when the data cannot tell (e.g. every score equals its threshold).
KNOWN_LOWER_IS_BETTER = {"bias", "toxicity", "hallucination"}


def newest_test_run(folder: Path) -> Path:
    """The most recent ``test_run_*`` file of a DEEPEVAL_RESULTS_FOLDER."""
    runs = [p for p in folder.glob("test_run_*") if p.is_file()]
    if not runs:
        raise ImportFormatError(f"{folder} contains no DeepEval test_run_* file.")
    return max(runs, key=lambda p: (p.stat().st_mtime, p.name))


def _load(path: Path) -> dict[str, Any]:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ImportFormatError(f"{path} is not valid JSON: {exc}") from exc
    if isinstance(doc, dict) and isinstance(doc.get("testRunData"), dict):
        doc = doc["testRunData"]
    if not isinstance(doc, dict) or not isinstance(doc.get("testCases"), list):
        raise ImportFormatError(
            f"{path} does not look like a DeepEval test run (no `testCases`). Set "
            "DEEPEVAL_RESULTS_FOLDER before running and import the test_run_*.json it writes."
        )
    return doc


def _direction(name: str, evidence: list[tuple[float, float, bool]]) -> tuple[bool, str | None]:
    """``(higher_is_better, note)`` from (score, threshold, success) triples."""
    informative = [(s, t, ok) for s, t, ok in evidence if s != t]
    higher = all(ok == (s >= t) for s, t, ok in informative)
    lower = all(ok == (s <= t) for s, t, ok in informative)
    if informative and higher != lower:
        return higher, None
    fallback = name.casefold().split(" [")[0].strip() not in KNOWN_LOWER_IS_BETTER
    if informative:
        return fallback, (
            f"metric {name!r}: success flags are inconsistent with a single direction; "
            f"assumed {'higher' if fallback else 'lower'} is better (override with "
            "--lower-is-better)."
        )
    return fallback, None


def read(path: Path, options: ImportOptions) -> list[ExternalSystem]:
    if path.is_dir():
        path = newest_test_run(path)
    doc = _load(path)
    ids = MetricIds(reserved=(PASS, "latency_ms", "cost_usd"))
    evidence: dict[str, list[tuple[float, float, bool]]] = {}
    metric_errors = 0
    cases: list[ExternalCase] = []

    for order, tc in enumerate(doc["testCases"]):
        if not isinstance(tc, Mapping):
            continue
        scores: dict[str, float | None] = {PASS: as_float(tc.get("success"))}
        for md in tc.get("metricsData") or []:
            if not isinstance(md, Mapping) or not md.get("name"):
                continue
            name = str(md["name"])
            mid = ids.get(name)
            score = as_float(md.get("score"))
            if md.get("error"):
                metric_errors += 1
                score = None
            scores[mid] = score
            threshold = as_float(md.get("threshold"))
            if score is not None and threshold is not None and md.get("success") is not None:
                evidence.setdefault(name, []).append((score, threshold, bool(md["success"])))

        metadata = tc.get("metadata") or tc.get("additionalMetadata") or {}
        metadata = metadata if isinstance(metadata, Mapping) else {}
        tags = [str(t) for t in tc.get("tags") or [] if t]
        tags += tags_from(metadata, options.tag_fields)
        completion = as_float(tc.get("completionTime"))
        order_value = tc.get("order")
        text_input = as_text(tc.get("input"))
        cases.append(
            ExternalCase(
                key=text_input,
                label=text_input,
                index=order_value if isinstance(order_value, int) else order,
                name=str(tc["name"]) if tc.get("name") else None,
                question=text_input,
                answer=as_text(tc.get("actualOutput")),
                tags=tuple(tags),
                scores=scores,
                latency_ms=None if completion is None else completion * 1000,
                cost_usd=as_float(tc.get("tokenCost")),
                usage=Usage(
                    prompt_tokens=int(as_float(tc.get("inputTokenCount")) or 0),
                    completion_tokens=int(as_float(tc.get("outputTokenCount")) or 0),
                ),
                raw={"deepeval_name": tc.get("name"), "order": order_value},
            )
        )

    notes: list[str] = []
    specs: list[MetricSpec] = [MetricSpec(PASS, "Pass rate (DeepEval)", True, True)]
    for spec in ids.specs:
        spec.higher_is_better, note = _direction(spec.name, evidence.get(spec.name, []))
        specs.append(spec)
        if note:
            notes.append(note)
    if metric_errors:
        notes.append(
            f"{metric_errors} metric evaluation(s) raised an error and were excluded "
            "for the case concerned."
        )
    conversational = doc.get("conversationalTestCases") or []
    if conversational:
        notes.append(f"{len(conversational)} conversational test case(s) are not imported.")

    return [
        ExternalSystem(
            name=path.stem,
            tool=TOOL,
            target={"source": path.name},
            cases=cases,
            metrics=specs,
            default_case_id="input",
            notes=notes,
        )
    ]
