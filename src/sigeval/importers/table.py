"""Any per-case table: CSV, TSV, JSON Lines or a JSON list of objects.

One row per case, one numeric column per metric. This covers, among others:

* **Ragas** — ``result.to_pandas().to_csv("ragas.csv", index=False)``;
* **lm-evaluation-harness** — the ``samples_*.jsonl`` written with ``--log_samples``
  (select the metric fields with ``--metrics acc,acc_norm``);
* your own spreadsheet or notebook export.

Columns are detected as follows (each can be forced with an option):

* **id**: ``--id-column``, else the first of ``id, case_id, test_id, question_id,
  sample_id, doc_id``; without one, cases are identified by their question text;
* **question** / **answer**: ``--question-column`` / ``--answer-column``, else common
  names (``question``, ``user_input``, ``input``… / ``answer``, ``response``, ``output``…);
* **metrics**: ``--metrics``, else every column whose non-empty values are all numeric
  or boolean (except ids and a few label-like names such as ``target``);
* an ``error`` column, when non-empty, marks the case as errored.

All metrics are taken as higher-is-better unless listed in ``--lower-is-better``
(columns named ``latency_ms`` and ``cost_usd`` are lower-is-better automatically).
"""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from sigeval.importers.base import (
    COST,
    LATENCY,
    ExternalCase,
    ExternalSystem,
    ImportFormatError,
    ImportOptions,
    MetricSpec,
    as_float,
    as_text,
    tags_from,
)

TOOL = "table"
ID_COLUMNS = ("id", "case_id", "test_id", "question_id", "sample_id", "doc_id")
QUESTION_COLUMNS = ("question", "user_input", "input", "query", "prompt")
ANSWER_COLUMNS = ("answer", "response", "output", "actual_output", "prediction")
NOT_METRICS = {"target", "label", "labels", "gold", "index", "idx", "order", "error"}
MISSING = {"", "nan", "none", "null", "na", "n/a"}


def _rows(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix not in {".jsonl", ".ndjson", ".json", ".csv", ".tsv", ".txt"}:
        raise ImportFormatError(
            f"{path}: unsupported extension {suffix!r} (use .csv, .tsv, .jsonl or .json)."
        )
    text = path.read_text(encoding="utf-8-sig")
    if suffix in {".jsonl", ".ndjson"}:
        try:
            rows: Any = [json.loads(line) for line in text.splitlines() if line.strip()]
        except json.JSONDecodeError as exc:
            raise ImportFormatError(f"{path}: invalid JSON line: {exc}") from exc
    elif suffix == ".json":
        try:
            rows = json.loads(text)
        except json.JSONDecodeError as exc:
            raise ImportFormatError(f"{path} is not valid JSON: {exc}") from exc
        if isinstance(rows, Mapping):
            rows = next((v for v in rows.values() if isinstance(v, list)), None)
    else:
        delimiter = "\t" if suffix == ".tsv" else ","
        if suffix == ".txt":
            try:
                delimiter = csv.Sniffer().sniff(text[:4096], delimiters=",;\t").delimiter
            except csv.Error:
                delimiter = ","
        rows = list(csv.DictReader(text.splitlines(), delimiter=delimiter))
    if not isinstance(rows, list) or not rows or not all(isinstance(r, Mapping) for r in rows):
        raise ImportFormatError(f"{path}: expected a non-empty table of rows (objects).")
    return [dict(r) for r in rows]


def _pick(columns: Sequence[str], forced: str | None, candidates: Sequence[str]) -> str | None:
    if forced:
        if forced not in columns:
            raise ImportFormatError(f"column {forced!r} not found; columns: {', '.join(columns)}")
        return forced
    lowered = {c.lower(): c for c in columns}
    return next((lowered[c] for c in candidates if c in lowered), None)


def _is_missing(value: Any) -> bool:
    return value is None or (isinstance(value, str) and value.strip().lower() in MISSING)


def _numeric_columns(rows: list[dict[str, Any]], columns: Sequence[str]) -> list[str]:
    out = []
    for col in columns:
        present = [r.get(col) for r in rows if not _is_missing(r.get(col))]
        if present and all(as_float(v) is not None for v in present):
            out.append(col)
    return out


def read(path: Path, options: ImportOptions) -> list[ExternalSystem]:
    rows = _rows(path)
    columns = list(dict.fromkeys(c for r in rows for c in r))
    id_col = _pick(columns, options.id_column, ID_COLUMNS)
    q_col = _pick(columns, options.question_column, QUESTION_COLUMNS)
    a_col = _pick(columns, options.answer_column, ANSWER_COLUMNS)
    for col in options.tag_fields:
        _pick(columns, col, ())
    error_col = next((c for c in columns if c.lower() == "error"), None)

    if options.metrics:
        metric_cols = [_pick(columns, m, ()) or m for m in options.metrics]
    else:
        reserved = {id_col, q_col, a_col, error_col, *options.tag_fields}
        metric_cols = [
            c
            for c in _numeric_columns(rows, columns)
            if c not in reserved and c.lower() not in NOT_METRICS
        ]
    if not metric_cols:
        raise ImportFormatError(
            f"{path}: no numeric metric column found; columns: {', '.join(columns)}. "
            "Name them with --metrics."
        )
    if id_col is None and q_col is None:
        raise ImportFormatError(
            f"{path}: no id or question column to identify cases; use --id-column."
        )

    specs = [
        MetricSpec(c, c, False, False) if c in {LATENCY, COST} else MetricSpec(c, c)
        for c in metric_cols
    ]
    cases: list[ExternalCase] = []
    for i, row in enumerate(rows):
        question = as_text(row.get(q_col)) if q_col else ""
        name = None if id_col is None or _is_missing(row.get(id_col)) else as_text(row[id_col])
        error_value = row.get(error_col) if error_col else None
        cases.append(
            ExternalCase(
                key=question or name or i,
                label=question or name or f"row {i}",
                index=i,
                name=name,
                question=question,
                answer=as_text(row.get(a_col)) if a_col else "",
                tags=tuple(tags_from(row, options.tag_fields)),
                scores={c: as_float(row.get(c)) for c in metric_cols},
                error=None if _is_missing(error_value) else as_text(error_value),
                raw={"row": i},
            )
        )

    return [
        ExternalSystem(
            name=path.stem,
            tool=TOOL,
            target={"source": path.name},
            cases=cases,
            metrics=specs,
            default_case_id="name" if id_col else "input",
        )
    ]
