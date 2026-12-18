from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from sigeval.cache import PredictionCache
from sigeval.dataset import Dataset
from sigeval.metrics import build_metric
from sigeval.runner import Runner, RunOptions
from sigeval.targets import OpenAICompatTarget, RetryableError, Target, build_target
from sigeval.types import Case, Document, Prediction

FAST = RunOptions(concurrency=4, timeout_s=1.0, max_retries=3, backoff_base_s=0.0)


def dataset(n: int = 6) -> Dataset:
    cases = tuple(
        Case(id=f"c{i}", question=f"q{i}", reference="yes", tags=("even" if i % 2 else "odd",))
        for i in range(n)
    )
    return Dataset(cases, "mem", "h")


class Scripted(Target):
    """Target whose behaviour per call is scripted, to exercise the runner."""

    kind = "scripted"

    def __init__(
        self,
        failures_before_success: int = 0,
        exc: type[Exception] = RetryableError,
        delay: float = 0.0,
    ) -> None:
        super().__init__(failures=failures_before_success, exc=exc.__name__, delay=delay)
        self.failures = failures_before_success
        self.exc = exc
        self.delay = delay
        self.calls: dict[str, int] = {}
        self.in_flight = 0
        self.max_in_flight = 0

    async def predict(self, case: Case) -> Prediction:
        self.calls[case.id] = self.calls.get(case.id, 0) + 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            if self.calls[case.id] <= self.failures:
                raise self.exc("transient")
            return Prediction(answer="yes")
        finally:
            self.in_flight -= 1


def test_happy_path_and_metadata() -> None:
    target = Scripted()
    run = Runner(target, [build_metric("exact_match")], FAST).run(dataset(), name="r")
    assert run.metadata.name == "r"
    assert run.metadata.metric_info["exact_match"]["higher_is_better"] is True
    assert run.scores("exact_match") == {f"c{i}": 1.0 for i in range(6)}
    assert run.results[0].question == "q0"


def test_retries_transient_errors() -> None:
    target = Scripted(failures_before_success=2)
    run = Runner(target, [build_metric("exact_match")], FAST).run(dataset())
    assert run.error_rate == 0
    assert set(target.calls.values()) == {3}


def test_gives_up_after_max_retries() -> None:
    target = Scripted(failures_before_success=10)
    run = Runner(target, [build_metric("token_f1")], FAST).run(dataset(2))
    assert run.error_rate == 1.0
    assert "gave up" in (run.results[0].prediction.error or "")
    # Failed predictions are scored (as wrong), not silently dropped.
    assert run.scores("token_f1") == {"c0": 0.0, "c1": 0.0}


def test_non_retryable_error_is_not_retried() -> None:
    target = Scripted(failures_before_success=1, exc=ValueError)
    run = Runner(target, [build_metric("exact_match")], FAST).run(dataset(2))
    assert run.error_rate == 1.0
    assert set(target.calls.values()) == {1}


def test_timeout_is_retried() -> None:
    target = Scripted(delay=0.2)
    opts = RunOptions(timeout_s=0.05, max_retries=1, backoff_base_s=0.0)
    run = Runner(target, [build_metric("exact_match")], opts).run(dataset(1))
    assert run.error_rate == 1.0
    assert target.calls["c0"] == 2


def test_concurrency_is_bounded() -> None:
    target = Scripted(delay=0.02)
    Runner(target, [build_metric("exact_match")], RunOptions(concurrency=3)).run(dataset(12))
    assert target.max_in_flight == 3


def test_metric_exception_is_contained() -> None:
    class Broken(type(build_metric("exact_match"))):  # type: ignore[misc]
        async def score(self, case, pred):  # type: ignore[no-untyped-def]
            raise RuntimeError("bug")

    run = Runner(Scripted(), [Broken()], FAST).run(dataset(1))
    assert run.results[0].scores["exact_match"].value is None
    assert "bug" in run.results[0].scores["exact_match"].detail["metric_error"]


def test_duplicate_metric_ids_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        Runner(Scripted(), [build_metric("token_f1"), build_metric("token_f1")])


def test_cache_round_trip(tmp_path: Path) -> None:
    cache = PredictionCache(tmp_path / "c.sqlite")
    first = Scripted()
    Runner(first, [build_metric("exact_match")], FAST, cache).run(dataset(3))
    second = Scripted()
    run = Runner(second, [build_metric("latency_ms")], FAST, cache).run(dataset(3))
    assert second.calls == {}
    assert cache.hits == 3
    assert all(r.prediction.cached for r in run.results)
    # Latency of cache hits is meaningless and must be excluded.
    assert run.scores("latency_ms") == {}


def test_cache_does_not_store_errors(tmp_path: Path) -> None:
    cache = PredictionCache(tmp_path / "c.sqlite")
    Runner(Scripted(failures_before_success=99), [build_metric("exact_match")], FAST, cache).run(
        dataset(1)
    )
    assert (
        cache.get(
            Scripted(failures_before_success=99).fingerprint, dataset(1).cases[0].fingerprint()
        )
        is None
    )


def test_cache_key_changes_with_config(tmp_path: Path) -> None:
    assert Scripted(delay=0.0).fingerprint != Scripted(delay=0.1).fingerprint


class TestPythonTarget:
    def test_file_callable_and_watch(self, tmp_path: Path) -> None:
        module = tmp_path / "sut.py"
        module.write_text(
            "def f(case, suffix=''):\n    return {'answer': case.question + suffix,"
            " 'retrieved': [{'id': 'd', 'text': 't'}]}\n"
        )
        corpus = tmp_path / "corpus.txt"
        corpus.write_text("v1")
        t = build_target(
            {
                "kind": "python",
                "callable": f"{module}:f",
                "params": {"suffix": "!"},
                "watch": [str(corpus)],
            }
        )
        pred = asyncio.run(t.predict(Case(id="x", question="hi")))
        assert pred.answer == "hi!"
        assert pred.retrieved == (Document(id="d", text="t"),)
        before = t.fingerprint
        corpus.write_text("v2")
        t2 = build_target(
            {
                "kind": "python",
                "callable": f"{module}:f",
                "params": {"suffix": "!"},
                "watch": [str(corpus)],
            }
        )
        assert t2.fingerprint != before

    def test_async_module_callable(self) -> None:
        t = build_target({"kind": "python", "callable": "tests.sut_module:async_answer"})
        assert asyncio.run(t.predict(Case(id="x", question="q"))).answer == "async:q"

    def test_bad_reference(self) -> None:
        with pytest.raises(ValueError, match="module:function"):
            build_target({"kind": "python", "callable": "nocolon"})

    def test_unknown_kind(self) -> None:
        with pytest.raises(ValueError, match="unknown target kind"):
            build_target({"kind": "nope"})


class TestOpenAITarget:
    def test_success_usage_and_cost(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("TEST_KEY", "sk-test")
        seen: list[httpx.Request] = []

        def handler(req: httpx.Request) -> httpx.Response:
            seen.append(req)
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "Paris [d1]"}}],
                    "usage": {"prompt_tokens": 1000, "completion_tokens": 500},
                },
            )

        t = OpenAICompatTarget(
            model="m",
            api_key_env="TEST_KEY",
            price_per_1k_input=0.5,
            price_per_1k_output=1.0,
            transport=httpx.MockTransport(handler),
        )
        case = Case(id="x", question="Capital?", context=(Document(id="d1", text="Paris."),))
        pred = asyncio.run(t.predict(case))
        assert pred.answer == "Paris [d1]"
        assert pred.cost_usd == pytest.approx(1.0)
        assert pred.retrieved == case.context
        assert seen[0].headers["authorization"] == "Bearer sk-test"
        assert "[d1] Paris." in seen[0].content.decode()
        assert "sk-test" not in str(t.config)

    @pytest.mark.parametrize("status", [429, 503])
    def test_retryable_status(self, status: int) -> None:
        t = OpenAICompatTarget(
            model="m", transport=httpx.MockTransport(lambda r: httpx.Response(status))
        )
        with pytest.raises(RetryableError):
            asyncio.run(t.predict(Case(id="x", question="q")))

    def test_client_error_is_fatal(self) -> None:
        t = OpenAICompatTarget(
            model="m", transport=httpx.MockTransport(lambda r: httpx.Response(400))
        )
        with pytest.raises(httpx.HTTPStatusError):
            asyncio.run(t.predict(Case(id="x", question="q")))
