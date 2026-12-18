"""Any OpenAI-compatible chat endpoint: OpenAI, Azure, vLLM, Ollama, LiteLLM proxy..."""

from __future__ import annotations

import os
import time
from typing import Any

import httpx

from sigeval.targets.base import RetryableError, Target
from sigeval.types import Case, Prediction, Usage

DEFAULT_SYSTEM = (
    "Answer the question using only the provided context. "
    "Cite the supporting passages with their ids in square brackets, e.g. [doc-1]. "
    "If the context does not contain the answer, say you don't know."
)

RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


def build_user_prompt(case: Case) -> str:
    if not case.context:
        return case.question
    ctx = "\n\n".join(f"[{d.id}] {d.text}" for d in case.context)
    return f"Context:\n{ctx}\n\nQuestion: {case.question}"


class OpenAICompatTarget(Target):
    kind = "openai"

    def __init__(
        self,
        model: str,
        base_url: str = "https://api.openai.com/v1",
        api_key_env: str = "OPENAI_API_KEY",
        system_prompt: str = DEFAULT_SYSTEM,
        temperature: float = 0.0,
        max_tokens: int = 512,
        timeout_s: float = 60.0,
        price_per_1k_input: float = 0.0,
        price_per_1k_output: float = 0.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        # The API key is deliberately *not* part of the config: it must never end up in
        # run artifacts, and it does not change model outputs.
        super().__init__(
            model=model,
            base_url=base_url.rstrip("/"),
            system_prompt=system_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        self._prices = (price_per_1k_input, price_per_1k_output)
        api_key = os.environ.get(api_key_env, "")
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.AsyncClient(
            base_url=self.config["base_url"],
            headers=headers,
            timeout=timeout_s,
            transport=transport,
        )

    async def predict(self, case: Case) -> Prediction:
        body: dict[str, Any] = {
            "model": self.config["model"],
            "temperature": self.config["temperature"],
            "max_tokens": self.config["max_tokens"],
            "messages": [
                {"role": "system", "content": self.config["system_prompt"]},
                {"role": "user", "content": build_user_prompt(case)},
            ],
        }
        start = time.perf_counter()
        try:
            resp = await self._client.post("/chat/completions", json=body)
        except (httpx.TimeoutException, httpx.TransportError) as exc:
            raise RetryableError(f"transport error: {exc!r}") from exc
        latency_ms = (time.perf_counter() - start) * 1000

        if resp.status_code in RETRYABLE_STATUS:
            raise RetryableError(f"HTTP {resp.status_code}: {resp.text[:200]}")
        resp.raise_for_status()
        data = resp.json()
        answer = data["choices"][0]["message"].get("content") or ""
        u = data.get("usage") or {}
        usage = Usage(
            prompt_tokens=int(u.get("prompt_tokens", 0)),
            completion_tokens=int(u.get("completion_tokens", 0)),
        )
        cost = (
            usage.prompt_tokens * self._prices[0] + usage.completion_tokens * self._prices[1]
        ) / 1000
        return Prediction(
            answer=answer,
            retrieved=case.context,
            latency_ms=latency_ms,
            usage=usage,
            cost_usd=cost,
        )

    async def aclose(self) -> None:
        await self._client.aclose()
