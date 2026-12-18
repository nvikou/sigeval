"""Async evaluation runner: bounded concurrency, timeouts, retries, caching."""

from __future__ import annotations

import asyncio
import random
import subprocess
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from sigeval import __version__
from sigeval.cache import PredictionCache
from sigeval.dataset import Dataset
from sigeval.metrics.base import Metric
from sigeval.targets.base import RetryableError, Target
from sigeval.types import Case, CaseResult, MetricScore, Prediction, RunMetadata, RunResult


@dataclass(frozen=True)
class RunOptions:
    concurrency: int = 8
    timeout_s: float = 120.0
    max_retries: int = 3
    backoff_base_s: float = 0.5
    backoff_max_s: float = 20.0
    seed: int = 0


ProgressFn = Callable[[int, int], None]


def _git_sha() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=2,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() or None


class Runner:
    def __init__(
        self,
        target: Target,
        metrics: Sequence[Metric],
        options: RunOptions | None = None,
        cache: PredictionCache | None = None,
    ) -> None:
        ids = [m.id for m in metrics]
        if len(set(ids)) != len(ids):
            raise ValueError(f"duplicate metric ids: {ids}")
        self.target = target
        self.metrics = list(metrics)
        self.options = options or RunOptions()
        self.cache = cache
        self._rng = random.Random(self.options.seed)

    async def _predict_with_retry(self, case: Case) -> Prediction:
        opts = self.options
        last_error = "unknown error"
        for attempt in range(opts.max_retries + 1):
            try:
                return await asyncio.wait_for(self.target.predict(case), opts.timeout_s)
            except (RetryableError, asyncio.TimeoutError) as exc:
                last_error = f"{type(exc).__name__}: {exc}" if str(exc) else type(exc).__name__
                if attempt == opts.max_retries:
                    break
                # Full-jitter exponential backoff (AWS architecture blog).
                cap = min(opts.backoff_max_s, opts.backoff_base_s * 2**attempt)
                await asyncio.sleep(self._rng.uniform(0, cap))
            except Exception as exc:  # non-retryable: record and move on
                return Prediction(answer="", error=f"{type(exc).__name__}: {exc}")
        return Prediction(answer="", error=f"gave up after retries: {last_error}")

    async def _evaluate_case(self, case: Case) -> CaseResult:
        pred: Prediction | None = None
        case_fp = case.fingerprint()
        if self.cache is not None:
            pred = self.cache.get(self.target.fingerprint, case_fp)
        if pred is None:
            pred = await self._predict_with_retry(case)
            if self.cache is not None:
                self.cache.put(self.target.fingerprint, case_fp, pred)

        async def safe(metric: Metric) -> MetricScore:
            try:
                return await metric.score(case, pred)
            except Exception as exc:
                return MetricScore(value=None, detail={"metric_error": f"{exc!r}"[:200]})

        scores = await asyncio.gather(*(safe(m) for m in self.metrics))
        return CaseResult(
            case_id=case.id,
            question=case.question,
            tags=case.tags,
            prediction=pred,
            scores={m.id: s for m, s in zip(self.metrics, scores, strict=True)},
        )

    async def arun(
        self, dataset: Dataset, name: str = "run", progress: ProgressFn | None = None
    ) -> RunResult:
        sem = asyncio.Semaphore(self.options.concurrency)
        done = 0
        total = len(dataset)

        async def bounded(case: Case) -> CaseResult:
            nonlocal done
            async with sem:
                result = await self._evaluate_case(case)
            done += 1
            if progress:
                progress(done, total)
            return result

        try:
            results = await asyncio.gather(*(bounded(c) for c in dataset))
        finally:
            await self.target.aclose()
            for m in self.metrics:
                await m.aclose()

        meta = RunMetadata(
            run_id=uuid.uuid4().hex[:12],
            name=name,
            sigeval_version=__version__,
            dataset_path=dataset.path,
            dataset_hash=dataset.hash,
            target=self.target.config,
            target_fingerprint=self.target.fingerprint,
            metrics=tuple(m.id for m in self.metrics),
            metric_info={
                m.id: {"name": m.name, "higher_is_better": m.higher_is_better, "bounded": m.bounded}
                for m in self.metrics
            },
            git_sha=_git_sha(),
            seed=self.options.seed,
        )
        return RunResult(metadata=meta, results=tuple(results))

    def run(
        self, dataset: Dataset, name: str = "run", progress: ProgressFn | None = None
    ) -> RunResult:
        return asyncio.run(self.arun(dataset, name=name, progress=progress))
