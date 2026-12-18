"""LLM-as-a-judge with explicit rubrics, structured output and robust parsing.

Design choices (see docs/METHODOLOGY.md):
* 1–5 integer scale with anchored rubric descriptions, mapped to [0, 1];
* the judge must answer with JSON ``{"reasoning": ..., "score": n}`` — reasoning first,
  so the score is conditioned on it;
* ``samples > 1`` averages independent judgements and reports their spread, which is a
  direct estimate of judge noise;
* any judge failure yields ``None`` (excluded) and is surfaced in the report — it is
  never silently converted into a low score.
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import re
import statistics
from typing import Any, ClassVar

import httpx

from sigeval.metrics.base import Metric, register
from sigeval.targets.openai_compat import RETRYABLE_STATUS
from sigeval.types import Case, MetricScore, Prediction

RUBRICS: dict[str, str] = {
    "correctness": (
        "Judge whether the ANSWER is factually consistent with the REFERENCE answer.\n"
        "5: fully correct and complete. 4: correct, minor omission. "
        "3: partially correct, a key element missing. 2: mostly incorrect. "
        "1: incorrect or contradicts the reference."
    ),
    "faithfulness": (
        "Judge whether every claim in the ANSWER is supported by the CONTEXT. "
        "Ignore whether claims are true in the world; only support by the context counts.\n"
        "5: every claim supported. 4: one minor unsupported detail. "
        "3: some unsupported claims. 2: mostly unsupported. 1: contradicts the context."
    ),
    "relevance": (
        "Judge whether the ANSWER addresses the QUESTION directly and concisely.\n"
        "5: direct and complete. 4: relevant with minor padding. 3: partially addresses it. "
        "2: mostly off-topic. 1: does not address the question."
    ),
}

_JSON_BLOCK = re.compile(r"\{.*\}", re.DOTALL)


def parse_judgement(text: str) -> tuple[int, str]:
    """Extract ``(score, reasoning)`` from a judge reply; raise ValueError if impossible."""
    match = _JSON_BLOCK.search(text)
    if match:
        try:
            obj = json.loads(match.group(0))
            score = int(obj["score"])
            if 1 <= score <= 5:
                return score, str(obj.get("reasoning", ""))
        except (ValueError, KeyError, TypeError):
            pass
    fallback = re.search(r"score\"?\s*[:=]\s*([1-5])\b", text, re.IGNORECASE)
    if fallback:
        return int(fallback.group(1)), text.strip()[:500]
    raise ValueError(f"unparseable judge output: {text[:120]!r}")


def build_judge_prompt(rubric: str, case: Case, pred: Prediction) -> str:
    parts = [f"QUESTION:\n{case.question}"]
    passages = pred.retrieved or case.context
    if passages:
        parts.append("CONTEXT:\n" + "\n".join(f"[{d.id}] {d.text}" for d in passages))
    if case.reference:
        parts.append(f"REFERENCE:\n{case.reference}")
    parts.append(f"ANSWER:\n{pred.answer}")
    return (
        f"{RUBRICS[rubric]}\n\n" + "\n\n".join(parts) + "\n\nRespond with JSON only: "
        '{"reasoning": "<one or two sentences>", "score": <integer 1-5>}'
    )


@register
class LLMJudge(Metric):
    name = "llm_judge"
    id_params = ("rubric",)
    description = "Rubric-based LLM grading (correctness, faithfulness or relevance)."
    _needs_reference: ClassVar[set[str]] = {"correctness"}

    def __init__(
        self,
        rubric: str = "correctness",
        model: str = "gpt-4o-mini",
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        samples: int = 1,
        temperature: float | None = None,
        max_retries: int = 4,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if rubric not in RUBRICS:
            raise ValueError(f"unknown rubric {rubric!r}; choose from {sorted(RUBRICS)}")
        if samples < 1:
            raise ValueError("samples must be >= 1")
        super().__init__(rubric=rubric)
        self.rubric = rubric
        self.model = model
        self.samples = samples
        # Several samples only make sense with some sampling noise.
        self.temperature = (
            temperature if temperature is not None else (0.0 if samples == 1 else 0.7)
        )
        self.max_retries = max_retries
        key = os.environ.get(api_key_env, "")
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {key}"} if key else {},
            timeout=60.0,
            transport=transport,
        )

    async def _ask(self, prompt: str) -> str:
        body: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [
                {"role": "system", "content": "You are a strict, calibrated evaluator."},
                {"role": "user", "content": prompt},
            ],
        }
        for attempt in range(self.max_retries + 1):
            try:
                resp = await self._client.post("/chat/completions", json=body)
                if resp.status_code not in RETRYABLE_STATUS:
                    resp.raise_for_status()
                    return str(resp.json()["choices"][0]["message"]["content"])
            except (httpx.TimeoutException, httpx.TransportError):
                pass
            if attempt < self.max_retries:
                await asyncio.sleep(min(2**attempt, 20) * (0.5 + random.random()))
        raise RuntimeError("judge endpoint kept failing")

    async def _one(self, prompt: str) -> tuple[int, str]:
        reply = await self._ask(prompt)
        try:
            return parse_judgement(reply)
        except ValueError:
            # One repair attempt: models occasionally wrap JSON in prose.
            return parse_judgement(await self._ask(prompt + "\nReturn ONLY the JSON object."))

    async def score(self, case: Case, pred: Prediction) -> MetricScore:
        if self.rubric in self._needs_reference and not case.reference:
            return MetricScore(value=None)
        if not pred.ok:
            return MetricScore(value=0.0, detail={"reason": "target error"})
        prompt = build_judge_prompt(self.rubric, case, pred)
        try:
            results = await asyncio.gather(*(self._one(prompt) for _ in range(self.samples)))
        except (RuntimeError, ValueError, httpx.HTTPError) as exc:
            return MetricScore(value=None, detail={"judge_error": str(exc)[:200]})
        raw = [s for s, _ in results]
        detail: dict[str, Any] = {"raw_scores": raw, "reasoning": results[0][1][:300]}
        if len(raw) > 1:
            detail["judge_sd"] = statistics.pstdev(raw) / 4
        return MetricScore(value=(statistics.fmean(raw) - 1) / 4, detail=detail)

    async def aclose(self) -> None:
        await self._client.aclose()
