"""promptfoo: the JSON written by ``promptfoo eval -o results.json`` (or ``.jsonl``).

Every (prompt, provider) pair in the file is a separate system. Per case it imports:

* ``pass_rate`` — 1 if the test passed all its assertions, else 0;
* ``score`` — promptfoo's weighted assertion score;
* every **named metric** (``metric:`` on an assertion), e.g. ``correctness``;
* ``latency_ms`` and ``cost_usd`` when promptfoo recorded them.

A row with ``failureReason == 2`` (provider error, timeout…) is an *error*, not a
failure: it has no scores and counts towards the error rate. Cases are identified by
their ``vars``, so reordering tests or exporting on another day does not break pairing.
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
    parse_timestamp,
    tags_from,
)
from sigeval.types import Usage

TOOL = "promptfoo"
FAILURE_ERROR = 2
QUESTION_VARS = ("question", "query", "input", "prompt", "user_input", "message")
PASS, SCORE = "pass_rate", "score"


def _load_rows(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    text = path.read_text(encoding="utf-8")
    try:
        doc: Any = json.loads(text)
    except json.JSONDecodeError:
        try:
            doc = [json.loads(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError as exc:
            raise ImportFormatError(f"{path} is neither JSON nor JSON Lines: {exc}") from exc

    header: dict[str, Any] = {}
    rows: Any = doc
    if isinstance(doc, dict):
        inner = doc.get("results")
        header = {"evalId": doc.get("evalId")}
        if isinstance(inner, dict):
            rows = inner.get("results")
            header.update(
                prompts=inner.get("prompts") or [],
                timestamp=inner.get("timestamp"),
                version=inner.get("version"),
            )
        else:
            rows = inner
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ImportFormatError(
            f"{path} does not look like promptfoo output "
            "(expected the file written by `promptfoo eval -o results.json`)."
        )
    if rows and not any(k in rows[0] for k in ("success", "gradingResult", "response")):
        raise ImportFormatError(f"{path}: rows have no `success`, `gradingResult` or `response`.")
    return rows, header


def _provider(row: Mapping[str, Any]) -> tuple[str, str]:
    p = row.get("provider")
    if isinstance(p, Mapping):
        pid = str(p.get("id") or "")
        return pid, str(p.get("label") or pid)
    return str(p or ""), str(p or "")


def _prompt(row: Mapping[str, Any], prompts: list[Any]) -> tuple[str, str]:
    idx = row.get("promptIdx")
    meta = prompts[idx] if isinstance(idx, int) and 0 <= idx < len(prompts) else {}
    p = row.get("prompt")
    p = p if isinstance(p, Mapping) else {}
    label = str(meta.get("label") or p.get("label") or "")
    raw = str(meta.get("raw") or p.get("raw") or label)
    return label, raw


def _is_error(row: Mapping[str, Any]) -> bool:
    if "failureReason" in row:
        return row.get("failureReason") == FAILURE_ERROR
    response = row.get("response")
    if isinstance(response, Mapping) and response.get("error"):
        return True
    return bool(row.get("error")) and not row.get("gradingResult")


def _usage(row: Mapping[str, Any]) -> Usage:
    response = row.get("response")
    tu = response.get("tokenUsage") if isinstance(response, Mapping) else None
    tu = tu if isinstance(tu, Mapping) else row.get("tokenUsage")
    if not isinstance(tu, Mapping):
        return Usage()
    return Usage(
        prompt_tokens=int(as_float(tu.get("prompt")) or 0),
        completion_tokens=int(as_float(tu.get("completion")) or 0),
    )


def _question(vars_: Mapping[str, Any], description: str, prompt_text: str) -> str:
    for key in QUESTION_VARS:
        if isinstance(vars_.get(key), str) and vars_[key]:
            return str(vars_[key])
    return description or prompt_text


def _case(
    row: Mapping[str, Any], order: int, ids: MetricIds, options: ImportOptions
) -> ExternalCase:
    test = row.get("testCase")
    test = test if isinstance(test, Mapping) else {}
    vars_ = row.get("vars") or test.get("vars") or {}
    vars_ = vars_ if isinstance(vars_, Mapping) else {}
    description = str(test.get("description") or "")
    prompt = row.get("prompt")
    prompt_text = str(prompt.get("raw") or "") if isinstance(prompt, Mapping) else ""
    response = row.get("response")
    response = response if isinstance(response, Mapping) else {}
    metadata = row.get("metadata") or test.get("metadata") or {}
    metadata = metadata if isinstance(metadata, Mapping) else {}

    error = None
    if _is_error(row):
        error = str(row.get("error") or response.get("error") or "promptfoo reported an error")

    scores: dict[str, float | None] = {
        PASS: as_float(row.get("success")),
        SCORE: as_float(row.get("score")),
    }
    grading = row.get("gradingResult")
    named = row.get("namedScores")
    if not named and isinstance(grading, Mapping):
        named = grading.get("namedScores")
    if isinstance(named, Mapping):
        for metric, value in named.items():
            scores[ids.get(str(metric))] = as_float(value)

    tags = [*tags_from(metadata, ["tags"]), *tags_from(metadata, options.tag_fields)]
    tags += [t for t in tags_from(vars_, options.tag_fields) if t not in tags]
    test_idx = row.get("testIdx")
    cost = row.get("cost", response.get("cost"))
    return ExternalCase(
        key=dict(vars_) if vars_ else (description or prompt_text),
        label=_question(vars_, description, prompt_text),
        index=test_idx if isinstance(test_idx, int) else order,
        name=description or None,
        question=_question(vars_, description, prompt_text),
        answer=as_text(response.get("output")),
        tags=tuple(tags),
        scores=scores,
        latency_ms=as_float(row.get("latencyMs")),
        cost_usd=as_float(cost),
        usage=_usage(row),
        error=error,
        cached=bool(response.get("cached")),
        raw={"promptfoo_id": row.get("id"), "testIdx": test_idx, "promptIdx": row.get("promptIdx")},
    )


def read(path: Path, options: ImportOptions) -> list[ExternalSystem]:
    rows, header = _load_rows(path)
    prompts = [p if isinstance(p, Mapping) else {} for p in header.get("prompts", [])]

    groups: dict[Any, list[tuple[int, dict[str, Any]]]] = {}
    for order, row in enumerate(rows):
        pid, plabel = _provider(row)
        key = row.get("promptIdx")
        if not isinstance(key, int):
            key = (pid, plabel, _prompt(row, prompts)[1])
        groups.setdefault(key, []).append((order, row))

    providers = [_provider(g[0][1])[1] for g in groups.values()]
    systems: list[ExternalSystem] = []
    for number, members in enumerate(groups.values()):
        first = members[0][1]
        pid, plabel = _provider(first)
        prompt_label, prompt_raw = _prompt(first, prompts)
        name = plabel or pid or "promptfoo"
        if providers.count(plabel) > 1:
            short = prompt_label if 0 < len(prompt_label) <= 40 else f"prompt {number}"
            name = f"{name} · {short}"
        ids = MetricIds(reserved=(PASS, SCORE, "latency_ms", "cost_usd"))
        cases = [_case(row, order, ids, options) for order, row in members]
        systems.append(
            ExternalSystem(
                name=name,
                tool=TOOL,
                target={
                    "provider": pid,
                    "label": plabel,
                    "prompt": prompt_raw[:500],
                    "eval_id": header.get("evalId"),
                },
                cases=cases,
                metrics=[
                    MetricSpec(PASS, "Pass rate (promptfoo)", higher_is_better=True, bounded=True),
                    MetricSpec(SCORE, "Score (promptfoo)", higher_is_better=True),
                    *ids.specs,
                ],
                default_case_id="input",
                aliases=tuple(a for a in (pid, plabel, prompt_label, str(number)) if a),
                created_at=parse_timestamp(header.get("timestamp")),
            )
        )
    return systems
