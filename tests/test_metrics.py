from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from sigeval.metrics import build_metric
from sigeval.metrics.judge import LLMJudge, parse_judgement
from sigeval.metrics.text import extract_citations, lcs_length, normalize, sentences
from sigeval.types import Case, Document, MetricScore, Prediction


def score(spec: str | dict[str, object], case: Case, pred: Prediction) -> MetricScore:
    return asyncio.run(build_metric(spec).score(case, pred))  # type: ignore[arg-type]


CASE = Case(
    id="c1",
    question="Who introduced the bootstrap?",
    reference="Bradley Efron introduced the bootstrap in 1979.",
    relevant_doc_ids=("boot", "efron"),
)
DOCS = (
    Document(id="boot", text="The bootstrap was introduced by Bradley Efron in 1979."),
    Document(id="other", text="Transformers use attention."),
    Document(id="efron", text="Efron is a statistician at Stanford."),
)


class TestText:
    def test_normalize(self) -> None:
        assert normalize("The  Bootstrap, [doc-1] in 1979!") == "bootstrap in 1979"

    def test_citations_deduplicated_in_order(self) -> None:
        assert extract_citations("a [x] b [y] c [x]") == ["x", "y"]

    def test_sentences(self) -> None:
        assert sentences("One. Two? Three!") == ["One.", "Two?", "Three!"]

    def test_lcs(self) -> None:
        assert lcs_length(["a", "b", "c", "d"], ["a", "c", "d", "e"]) == 3
        assert lcs_length([], ["a"]) == 0


class TestLexical:
    def test_exact_match_normalised(self) -> None:
        pred = Prediction(answer="bradley efron introduced the bootstrap in 1979")
        assert score("exact_match", CASE, pred).value == 1.0

    def test_token_f1(self) -> None:
        case = Case(id="x", question="q", reference="red green blue")
        pred = Prediction(answer="red green yellow orange")
        # precision 2/4, recall 2/3 -> F1 = 4/7
        assert score("token_f1", case, pred).value == pytest.approx(4 / 7)

    def test_token_f1_no_overlap(self) -> None:
        case = Case(id="x", question="q", reference="alpha")
        assert score("token_f1", case, Prediction(answer="beta")).value == 0.0

    def test_rouge_l(self) -> None:
        case = Case(id="x", question="q", reference="w x y z")
        pred = Prediction(answer="w y z v")
        assert score("rouge_l", case, pred).value == pytest.approx(0.75)

    @pytest.mark.parametrize("metric", ["exact_match", "token_f1", "rouge_l"])
    def test_undefined_without_reference(self, metric: str) -> None:
        case = Case(id="x", question="q")
        assert score(metric, case, Prediction(answer="a")).value is None


class TestGrounding:
    def test_supported_answer(self) -> None:
        pred = Prediction(
            answer="Bradley Efron introduced the bootstrap in 1979. [boot]", retrieved=DOCS
        )
        assert score("groundedness", CASE, pred).value == 1.0

    def test_hallucinated_sentence(self) -> None:
        pred = Prediction(
            answer="Efron introduced the bootstrap in 1979. It was invented on Mars by robots.",
            retrieved=DOCS,
        )
        s = score("groundedness", CASE, pred)
        assert s.value == 0.5
        assert "Mars" in s.detail["unsupported"][0]

    def test_threshold_validation(self) -> None:
        with pytest.raises(ValueError, match="threshold"):
            build_metric({"name": "groundedness", "threshold": 0})

    def test_citation_precision_recall(self) -> None:
        pred = Prediction(answer="x [boot] [other]")
        assert score("citation_precision", CASE, pred).value == 0.5
        assert score("citation_recall", CASE, pred).value == 0.5

    def test_explicit_citations_take_precedence(self) -> None:
        pred = Prediction(answer="no inline cites", citations=("boot", "efron"))
        assert score("citation_recall", CASE, pred).value == 1.0

    def test_no_citations_precision_undefined(self) -> None:
        assert score("citation_precision", CASE, Prediction(answer="x")).value is None


class TestRetrieval:
    def test_recall_at_k(self) -> None:
        pred = Prediction(answer="", retrieved=DOCS)
        assert score({"name": "recall_at_k", "k": 1}, CASE, pred).value == 0.5
        assert score({"name": "recall_at_k", "k": 3}, CASE, pred).value == 1.0

    def test_mrr(self) -> None:
        pred = Prediction(answer="", retrieved=(DOCS[1], DOCS[0]))
        assert score("mrr", CASE, pred).value == 0.5

    def test_ndcg(self) -> None:
        perfect = Prediction(answer="", retrieved=(DOCS[0], DOCS[2], DOCS[1]))
        assert score({"name": "ndcg_at_k", "k": 3}, CASE, perfect).value == pytest.approx(1.0)
        worse = Prediction(answer="", retrieved=DOCS)
        assert 0 < score({"name": "ndcg_at_k", "k": 3}, CASE, worse).value < 1  # type: ignore[operator]

    def test_invalid_k(self) -> None:
        with pytest.raises(ValueError, match="k must"):
            build_metric({"name": "recall_at_k", "k": 0})


class TestOperational:
    def test_latency_excludes_cache_hits_and_errors(self) -> None:
        assert score("latency_ms", CASE, Prediction(answer="", latency_ms=12)).value == 12
        assert score("latency_ms", CASE, Prediction(answer="", cached=True)).value is None
        assert score("latency_ms", CASE, Prediction(answer="", error="x")).value is None

    def test_error_rate(self) -> None:
        assert score("error_rate", CASE, Prediction(answer="", error="x")).value == 1.0


class TestRegistry:
    def test_ids(self) -> None:
        assert build_metric("token_f1").id == "token_f1"
        assert build_metric({"name": "recall_at_k", "k": 3}).id == "recall_at_k@3"
        assert build_metric("recall_at_k").id == "recall_at_k"
        assert build_metric({"name": "token_f1", "id": "f1"}).id == "f1"
        judge = build_metric({"name": "llm_judge", "rubric": "faithfulness", "model": "m"})
        assert judge.id == "llm_judge@faithfulness"

    def test_unknown(self) -> None:
        with pytest.raises(ValueError, match="unknown metric"):
            build_metric("nope")


class TestJudge:
    @pytest.mark.parametrize(
        ("text", "expected"),
        [
            ('{"reasoning": "ok", "score": 4}', 4),
            ('Sure!\n```json\n{"reasoning": "fine", "score": 5}\n```', 5),
            ("reasoning blah. score: 2", 2),
        ],
    )
    def test_parse(self, text: str, expected: int) -> None:
        assert parse_judgement(text)[0] == expected

    @pytest.mark.parametrize("text", ['{"score": 9}', "no score here"])
    def test_parse_rejects(self, text: str) -> None:
        with pytest.raises(ValueError, match="unparseable"):
            parse_judgement(text)

    @staticmethod
    def _transport(replies: list[httpx.Response]) -> tuple[httpx.MockTransport, list[dict]]:  # type: ignore[type-arg]
        seen: list[dict] = []  # type: ignore[type-arg]

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(json.loads(request.content))
            return replies.pop(0)

        return httpx.MockTransport(handler), seen

    @staticmethod
    def _ok(content: str) -> httpx.Response:
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    def test_score_mapping_and_prompt(self) -> None:
        transport, seen = self._transport([self._ok('{"reasoning": "r", "score": 5}')])
        judge = LLMJudge(rubric="correctness", transport=transport)
        s = asyncio.run(judge.score(CASE, Prediction(answer="Efron, 1979")))
        assert s.value == 1.0
        prompt = seen[0]["messages"][1]["content"]
        assert "REFERENCE" in prompt
        assert "Efron, 1979" in prompt

    def test_retries_then_succeeds(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def no_sleep(_: float) -> None:
            return None

        monkeypatch.setattr("sigeval.metrics.judge.asyncio.sleep", no_sleep)
        transport, _ = self._transport(
            [httpx.Response(429), httpx.Response(503), self._ok('{"score": 3}')]
        )
        judge = LLMJudge(transport=transport)
        assert asyncio.run(judge.score(CASE, Prediction(answer="a"))).value == 0.5

    def test_samples_report_spread(self) -> None:
        transport, _ = self._transport([self._ok('{"score": 5}'), self._ok('{"score": 3}')])
        judge = LLMJudge(samples=2, transport=transport)
        s = asyncio.run(judge.score(CASE, Prediction(answer="a")))
        assert s.value == 0.75
        assert s.detail["judge_sd"] == pytest.approx(0.25)

    def test_failure_is_excluded_not_zero(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def no_sleep(_: float) -> None:
            return None

        monkeypatch.setattr("sigeval.metrics.judge.asyncio.sleep", no_sleep)
        transport, _ = self._transport([httpx.Response(500)] * 3)
        judge = LLMJudge(transport=transport, max_retries=2)
        s = asyncio.run(judge.score(CASE, Prediction(answer="a")))
        assert s.value is None
        assert "judge_error" in s.detail

    def test_correctness_needs_reference(self) -> None:
        judge = LLMJudge(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
        case = Case(id="x", question="q")
        assert asyncio.run(judge.score(case, Prediction(answer="a"))).value is None

    def test_rubric_validation(self) -> None:
        with pytest.raises(ValueError, match="rubric"):
            LLMJudge(rubric="vibes")
