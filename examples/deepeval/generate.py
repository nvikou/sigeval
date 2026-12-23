"""Produce the two DeepEval test runs used by this example, without any API key.

The metrics are simple offline stand-ins for LLM-judged ones, so the example is
reproducible; sigeval imports GEval, AnswerRelevancy, Faithfulness... the same way.

    pip install deepeval
    python generate.py baseline
    python generate.py candidate
"""

from __future__ import annotations

import csv
import os
import shutil
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).parent
variant = sys.argv[1]
assert variant in {"baseline", "candidate"}, "usage: python generate.py baseline|candidate"

tmp = tempfile.mkdtemp()
os.environ["DEEPEVAL_RESULTS_FOLDER"] = tmp
os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")

from deepeval import evaluate  # noqa: E402
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig  # noqa: E402
from deepeval.metrics import BaseMetric  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402

BASELINE_WRONG = {0, 1, 2, 10, 16, 19, 26, 28, 39, 42, 48, 50, 55}
CANDIDATE_WRONG = {2, 19, 42, 55}


class _Offline(BaseMetric):
    higher_is_better = True

    def __init__(self, threshold: float) -> None:
        self.threshold = threshold

    def value(self, case: LLMTestCase) -> float:
        raise NotImplementedError

    def measure(self, test_case: LLMTestCase, *args: object, **kwargs: object) -> float:
        self.score = self.value(test_case)
        ok = self.score >= self.threshold if self.higher_is_better else self.score <= self.threshold
        self.success = ok
        return self.score

    async def a_measure(self, test_case: LLMTestCase, *args: object, **kwargs: object) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return bool(self.success)


class Correctness(_Offline):
    __name__ = "Answer Correctness"

    def value(self, case: LLMTestCase) -> float:
        return float((case.expected_output or "").lower() in case.actual_output.lower())


class Conciseness(_Offline):
    __name__ = "Conciseness"

    def value(self, case: LLMTestCase) -> float:
        words = len(case.actual_output.split())
        return 1.0 if words <= 6 else max(0.0, 1 - (words - 6) / 12)


class UnsupportedWords(_Offline):
    __name__ = "Unsupported Words"
    higher_is_better = False

    def value(self, case: LLMTestCase) -> float:
        known = set((case.input + " " + (case.expected_output or "")).lower().split())
        words = [w.strip(".,!?").lower() for w in case.actual_output.split()]
        return sum(w not in known for w in words) / max(len(words), 1)


cases = []
with open(HERE / "questions.csv", encoding="utf-8") as fh:
    for i, row in enumerate(csv.DictReader(fh)):
        wrong = i in (CANDIDATE_WRONG if variant == "candidate" else BASELINE_WRONG)
        spread = (i * 7 + (3 if variant == "candidate" else 0)) % 25
        answer = row["wrong_answer"] if wrong else row["answer"]
        output = f"The answer is {answer}." if variant == "candidate" else f"{answer}."
        cases.append(
            LLMTestCase(
                input=row["question"],
                actual_output=output,
                expected_output=row["answer"],
                tags=[row["topic"]],
                completion_time=round(
                    0.48 + 0.006 * spread + (0.05 if variant == "candidate" else 0), 3
                ),
                token_cost=round(
                    2.4e-5 + 2e-7 * spread + (3e-6 if variant == "candidate" else 0), 9
                ),
            )
        )

evaluate(
    test_cases=cases,
    metrics=[Correctness(0.5), Conciseness(0.5), UnsupportedWords(0.5)],
    async_config=AsyncConfig(run_async=False),
    display_config=DisplayConfig(print_results=False, show_indicator=False),
)

produced = sorted(Path(tmp).glob("test_run_*"))
assert produced, "DeepEval did not write a test run (is DEEPEVAL_RESULTS_FOLDER supported?)"
target = HERE / "results" / f"{variant}.json"
shutil.copy(produced[-1], target)
print(f"wrote {target}")
