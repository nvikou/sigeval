from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path

import numpy as np
import pytest

from sigeval.types import CaseResult, MetricScore, Prediction, RunMetadata, RunResult

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "rag_demo"

MakeRun = Callable[..., RunResult]


def _make_run(
    scores: dict[str, Sequence[float | None]],
    name: str = "run",
    tags: Sequence[Sequence[str]] | None = None,
    errors: Sequence[bool] | None = None,
    dataset_hash: str = "d0",
    info: dict[str, dict[str, object]] | None = None,
) -> RunResult:
    n = len(next(iter(scores.values())))
    results = []
    for i in range(n):
        err = errors[i] if errors else False
        results.append(
            CaseResult(
                case_id=f"c{i:03d}",
                question=f"question {i}",
                tags=tuple(tags[i]) if tags else (),
                prediction=Prediction(answer="" if err else "a", error="boom" if err else None),
                scores={m: MetricScore(value=v[i]) for m, v in scores.items()},
            )
        )
    meta = RunMetadata(
        run_id=name,
        name=name,
        sigeval_version="test",
        dataset_path="mem",
        dataset_hash=dataset_hash,
        target={"kind": "test"},
        target_fingerprint=name,
        metrics=tuple(scores),
        metric_info=info or {},
    )
    return RunResult(metadata=meta, results=tuple(results))


@pytest.fixture
def make_run() -> MakeRun:
    return _make_run


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)
