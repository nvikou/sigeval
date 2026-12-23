from __future__ import annotations

import csv
import json
import random
from pathlib import Path

import pytest

from sigeval.compare import compare
from sigeval.gate import GatePolicy, Status, evaluate_gate
from sigeval.importers import ImportFormatError, ImportOptions, load_runs, read_systems, select
from sigeval.importers.base import (
    ExternalCase,
    ExternalSystem,
    MetricIds,
    MetricSpec,
    as_float,
    build_run,
    metric_slug,
    parse_timestamp,
    slugify,
)
from sigeval.types import RunResult

ROOT = Path(__file__).resolve().parents[1]
FIX = ROOT / "tests" / "fixtures"
PF_EXAMPLE = ROOT / "examples" / "promptfoo" / "results"
DE_EXAMPLE = ROOT / "examples" / "deepeval" / "results"


def by_question(run: RunResult) -> dict[str, dict[str, float | None]]:
    return {r.question: {m: s.value for m, s in r.scores.items()} for r in run.results}


# --------------------------------------------------------------------------- promptfoo


def test_promptfoo_splits_one_run_per_provider() -> None:
    systems = read_systems("promptfoo", FIX / "promptfoo_two_providers.json")
    assert [s.name for s in systems] == ["baseline", "candidate"]
    runs = load_runs("promptfoo", FIX / "promptfoo_two_providers.json")
    base, cand = runs
    assert base.metadata.metrics == (
        "pass_rate",
        "score",
        "correctness",
        "brevity",
        "latency_ms",
        "cost_usd",
    )
    assert base.metadata.target["kind"] == "import:promptfoo"
    assert base.metadata.dataset_hash == cand.metadata.dataset_hash
    assert base.metadata.created_at.year >= 2024


def test_promptfoo_scores_errors_and_missing_named_metrics() -> None:
    base = load_runs("promptfoo", FIX / "promptfoo_two_providers.json", system="baseline")[0]
    scores = by_question(base)
    paris = scores["What is the capital of France?"]
    assert paris["pass_rate"] == 0.0
    assert paris["correctness"] == 0.0
    assert paris["brevity"] == 1.0
    assert paris["cost_usd"] == pytest.approx(0.0004)
    assert scores["What is 2+2?"]["correctness"] is None
    assert scores["What is 2+2?"]["pass_rate"] == 1.0

    boom = next(r for r in base.results if "BOOM" in r.question)
    assert boom.prediction.error == "upstream 500: model overloaded"
    assert all(s.value is None for s in boom.scores.values())
    assert base.error_rate == pytest.approx(0.25)
    failed = next(r for r in base.results if "Hamlet" in r.question)
    assert failed.prediction.error is None


def test_promptfoo_jsonl_matches_json() -> None:
    a = load_runs("promptfoo", FIX / "promptfoo_two_providers.json", system="candidate")[0]
    b = load_runs("promptfoo", FIX / "promptfoo_two_providers.jsonl", system="candidate")[0]
    assert [r.case_id for r in a.results] == [r.case_id for r in b.results]
    strip = {"latency_ms"}
    for ra, rb in zip(a.results, b.results, strict=True):
        assert {k: v for k, v in ra.scores.items() if k not in strip} == {
            k: v for k, v in rb.scores.items() if k not in strip
        }


def test_promptfoo_case_ids_survive_reordering(tmp_path: Path) -> None:
    doc = json.loads((FIX / "promptfoo_two_providers.json").read_text())
    rows = doc["results"]["results"]
    random.Random(3).shuffle(rows)
    for r in rows:
        r["testIdx"] = 3 - r["testIdx"]
    shuffled = tmp_path / "shuffled.json"
    shuffled.write_text(json.dumps(doc))
    a = load_runs("promptfoo", FIX / "promptfoo_two_providers.json", system="baseline")[0]
    b = load_runs("promptfoo", shuffled, system="baseline")[0]
    assert {r.case_id: r.scores for r in a.results} == {r.case_id: r.scores for r in b.results}
    by_index = load_runs("promptfoo", shuffled, ImportOptions(case_id="index"), system="baseline")[
        0
    ]
    assert sorted(r.case_id for r in by_index.results) == ["0", "1", "2", "3"]


def test_promptfoo_system_selection() -> None:
    systems = read_systems("promptfoo", FIX / "promptfoo_two_providers.json")
    assert select(systems, "CANDIDATE")[0].name == "candidate"
    assert select(systems, "0")[0].name == "baseline"
    with pytest.raises(ImportFormatError, match="several systems"):
        select(systems, "file://provider.js")
    with pytest.raises(ImportFormatError, match="no system matches"):
        select(systems, "gpt-5")
    with pytest.raises(ImportFormatError, match="one system"):
        load_runs("promptfoo", FIX / "promptfoo_two_providers.json", name="x")


def test_promptfoo_case_id_by_name_needs_descriptions() -> None:
    path = FIX / "promptfoo_two_providers.json"
    with pytest.raises(ImportFormatError, match="no name"):
        load_runs("promptfoo", path, ImportOptions(case_id="name"), system="baseline")


def test_promptfoo_rejects_other_files(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"results": {"results": [{"foo": 1}]}}))
    with pytest.raises(ImportFormatError, match="success"):
        read_systems("promptfoo", bad)
    bad.write_text(json.dumps({"hello": "world"}))
    with pytest.raises(ImportFormatError, match="promptfoo output"):
        read_systems("promptfoo", bad)
    bad.write_text("{not json\n")
    with pytest.raises(ImportFormatError, match="neither JSON"):
        read_systems("promptfoo", bad)


def test_promptfoo_example_tells_noise_from_real_changes() -> None:
    opts = ImportOptions(tag_fields=("topic",))
    base = load_runs("promptfoo", PF_EXAMPLE / "baseline.json", opts)[0]
    cand = load_runs("promptfoo", PF_EXAMPLE / "candidate.json", opts)[0]
    assert len(base.results) == len(cand.results) == 60
    assert set(base.results[0].tags) == {"geography"}

    cmp = compare(base, cand, seed=1)
    pass_rate = cmp.get("pass_rate")
    conciseness = cmp.get("conciseness")
    latency = cmp.get("latency_ms")
    assert pass_rate is not None
    assert conciseness is not None
    assert latency is not None
    assert pass_rate.diff == pytest.approx(2 / 60)
    assert pass_rate.p_adjusted > 0.5
    assert conciseness.diff < -0.1
    assert conciseness.p_adjusted < 0.01
    assert latency.diff > 20
    assert not latency.bounded

    gate = evaluate_gate(cmp, GatePolicy())
    checks = gate.by_metric()
    assert checks["pass_rate"].status is Status.PASS
    assert checks["conciseness"].status is Status.FAIL
    assert "latency_ms" not in checks
    assert not gate.passed


# --------------------------------------------------------------------------- DeepEval


def test_deepeval_metrics_directions_and_errors() -> None:
    run = load_runs("deepeval", FIX / "deepeval_test_run.json")[0]
    assert run.metadata.metrics == (
        "pass_rate",
        "word_overlap",
        "brevity",
        "latency_ms",
        "cost_usd",
    )
    assert run.metadata.metric_info["word_overlap"]["name"] == "Word Overlap"
    scores = by_question(run)
    assert scores["BOOM: explode"]["word_overlap"] is None
    assert scores["BOOM: explode"]["brevity"] == 1.0
    assert scores["What is the capital of France?"]["latency_ms"] == pytest.approx(800.0)
    assert run.error_rate == 0.0
    first = run.results[0]
    assert first.tags == ("geo",)
    assert first.prediction.answer == "Paris is the capital of France."


def test_deepeval_wrapped_latest_run_is_equivalent() -> None:
    a = load_runs("deepeval", FIX / "deepeval_test_run.json")[0]
    b = load_runs("deepeval", FIX / "deepeval_latest_test_run.json")[0]
    assert [r.case_id for r in a.results] == [r.case_id for r in b.results]


def test_deepeval_metadata_tags_and_case_names() -> None:
    opts = ImportOptions(tag_fields=("topic",))
    run = load_runs("deepeval", FIX / "deepeval_test_run.json", opts)[0]
    assert next(r for r in run.results if r.question == "What is 2+2?").tags == ("math",)
    named = load_runs("deepeval", FIX / "deepeval_test_run.json", ImportOptions(case_id="name"))
    assert [r.case_id for r in named[0].results][:2] == ["case-0", "test_case_1"]


def test_deepeval_example_reads_lower_is_better_from_success_flags() -> None:
    base = load_runs("deepeval", DE_EXAMPLE / "baseline.json")[0]
    cand = load_runs("deepeval", DE_EXAMPLE / "candidate.json")[0]
    assert base.metadata.metric_info["unsupported_words"]["higher_is_better"] is False
    assert base.metadata.metric_info["answer_correctness"]["higher_is_better"] is True
    cmp = compare(base, cand, seed=0)
    correctness = cmp.get("answer_correctness")
    unsupported = cmp.get("unsupported_words")
    pass_rate = cmp.get("pass_rate")
    assert correctness is not None
    assert unsupported is not None
    assert pass_rate is not None
    assert correctness.improvement == pytest.approx(0.15)
    assert correctness.p_adjusted < 0.05
    assert unsupported.improvement < -0.2
    assert unsupported.p_adjusted < 0.01
    assert pass_rate.improvement < -0.1
    assert pass_rate.p_adjusted > 0.05
    checks = evaluate_gate(cmp, GatePolicy()).by_metric()
    assert checks["answer_correctness"].status is Status.IMPROVED
    assert checks["unsupported_words"].status is Status.FAIL
    assert checks["pass_rate"].status is Status.WARN


def _deepeval_doc(metrics: list[dict[str, object]], **extra: object) -> dict[str, object]:
    return {
        "testCases": [
            {
                "name": f"t{i}",
                "input": f"q{i}",
                "actualOutput": "a",
                "success": True,
                "metricsData": [metrics[i]],
            }
            for i in range(len(metrics))
        ],
        **extra,
    }


def test_deepeval_direction_fallbacks(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    ties = [{"name": "Toxicity", "score": 0.5, "threshold": 0.5, "success": True}] * 3
    path.write_text(json.dumps(_deepeval_doc(ties)))
    run = load_runs("deepeval", path)[0]
    assert run.metadata.metric_info["toxicity"]["higher_is_better"] is False

    messy = [
        {"name": "Odd", "score": 0.9, "threshold": 0.5, "success": False},
        {"name": "Odd", "score": 0.1, "threshold": 0.5, "success": False},
    ]
    path.write_text(json.dumps(_deepeval_doc(messy, conversationalTestCases=[{"x": 1}])))
    run, notes = build_run(read_systems("deepeval", path)[0], path)
    assert run.metadata.metric_info["odd"]["higher_is_better"] is True
    assert any("inconsistent" in n for n in notes)
    assert any("conversational" in n for n in notes)

    over = load_runs("deepeval", path, ImportOptions(lower_is_better=("Odd",)))[0]
    assert over.metadata.metric_info["odd"]["higher_is_better"] is False


def test_deepeval_rejects_other_files(tmp_path: Path) -> None:
    path = tmp_path / "x.json"
    path.write_text("[]")
    with pytest.raises(ImportFormatError, match="DeepEval test run"):
        read_systems("deepeval", path)
    path.write_text("{")
    with pytest.raises(ImportFormatError, match="not valid JSON"):
        read_systems("deepeval", path)


# --------------------------------------------------------------------------- table


def test_table_ragas_style_csv(tmp_path: Path) -> None:
    path = tmp_path / "ragas.csv"
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["user_input", "retrieved_contexts", "response", "faithfulness", "answer_relevancy"]
        )
        w.writerow(["What is BCa?", "['ctx']", "A bootstrap CI", "1.0", "0.91"])
        w.writerow(["What is Holm?", "['ctx']", "A correction", "nan", "0.80"])
        w.writerow(["What is d_z?", "['ctx']", "An effect size", "0.5", ""])
    run = load_runs("table", path)[0]
    assert run.metadata.metrics == ("faithfulness", "answer_relevancy")
    scores = by_question(run)
    assert scores["What is Holm?"]["faithfulness"] is None
    assert scores["What is d_z?"]["answer_relevancy"] is None
    assert run.results[0].prediction.answer == "A bootstrap CI"
    assert run.results[0].case_id.startswith("what-is-bca-")


def test_table_lm_eval_style_jsonl(tmp_path: Path) -> None:
    path = tmp_path / "samples_arc.jsonl"
    rows = [
        {
            "doc_id": i,
            "doc": {"q": "x"},
            "target": 2,
            "acc": float(i % 2),
            "acc_norm": 1.0,
            "filter": "none",
            "latency_ms": 100 + i,
        }
        for i in range(6)
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows))
    run = load_runs("table", path)[0]
    assert run.metadata.metrics == ("acc", "acc_norm", "latency_ms")
    assert [r.case_id for r in run.results][:2] == ["0", "1"]
    assert run.metadata.metric_info["latency_ms"]["higher_is_better"] is False
    only = load_runs("table", path, ImportOptions(metrics=("acc",)))[0]
    assert only.metadata.metrics == ("acc",)


def test_table_json_tsv_errors_and_options(tmp_path: Path) -> None:
    js = tmp_path / "r.json"
    js.write_text(
        json.dumps(
            {
                "rows": [
                    {"id": "a", "q": "one", "ok": True, "error": ""},
                    {"id": "b", "q": "two", "ok": False, "error": "timeout"},
                ]
            }
        )
    )
    run = load_runs("table", js, ImportOptions(question_column="q", tag_fields=("id",)))[0]
    assert run.metadata.metrics == ("ok",)
    assert run.results[1].prediction.error == "timeout"
    assert run.results[0].tags == ("a",)
    assert run.error_rate == 0.5

    tsv = tmp_path / "r.tsv"
    tsv.write_text("case_id\tscore\nx\t0.5\ny\t0.7\n")
    assert [r.case_id for r in load_runs("table", tsv)[0].results] == ["x", "y"]

    with pytest.raises(ImportFormatError, match="not found"):
        load_runs("table", tsv, ImportOptions(id_column="nope"))
    xlsx = tmp_path / "r.xlsx"
    xlsx.write_bytes(b"PK")
    with pytest.raises(ImportFormatError, match="unsupported extension"):
        read_systems("table", xlsx)
    words = tmp_path / "w.csv"
    words.write_text("question,answer\nhi,there\n")
    with pytest.raises(ImportFormatError, match="no numeric metric"):
        load_runs("table", words)
    anon = tmp_path / "anon.csv"
    anon.write_text("x,score\n1,0.5\n")
    with pytest.raises(ImportFormatError, match="identify cases"):
        load_runs("table", anon)
    empty = tmp_path / "e.jsonl"
    empty.write_text("")
    with pytest.raises(ImportFormatError, match="non-empty"):
        read_systems("table", empty)


# --------------------------------------------------------------------------- shared


def test_helpers() -> None:
    assert (
        slugify("What is the capital of Brasília, really? And why?")
        == "what-is-the-capital-of-brasilia"
    )
    assert slugify("!!!") == ""
    assert metric_slug("Correctness [GEval]") == "correctness_geval"
    assert metric_slug("") == "metric"
    ids = MetricIds(reserved=("score",))
    assert ids.get("Score") == "score_2"
    assert ids.get("score!") == "score_3"
    assert ids.get("Score") == "score_2"
    assert as_float("TRUE") == 1.0
    assert as_float("no") == 0.0
    assert as_float("1e-3") == 0.001
    assert as_float("abc") is None
    assert as_float(float("nan")) is None
    assert as_float([1]) is None
    assert as_float(object()) is None
    assert parse_timestamp("2026-01-02T03:04:05.000Z") is not None
    assert parse_timestamp("yesterday") is None
    assert parse_timestamp(None) is None


def _system(keys: list[str]) -> ExternalSystem:
    return ExternalSystem(
        name="s",
        tool="test",
        target={},
        cases=[
            ExternalCase(key=k, label=k, index=i, scores={"m": 1.0}) for i, k in enumerate(keys)
        ],
        metrics=[MetricSpec("m", "M")],
    )


def test_duplicates_unknown_metrics_and_empty_runs(tmp_path: Path) -> None:
    run, notes = build_run(_system(["same", "same", "other"]), tmp_path)
    assert [r.case_id.split("-")[0] for r in run.results] == ["same", "same", "other"]
    assert run.results[1].case_id.endswith("~2")
    assert any("numbered" in n for n in notes)
    with pytest.raises(ImportFormatError, match="unknown metric"):
        build_run(_system(["a"]), tmp_path, ImportOptions(metrics=("zzz",)))
    with pytest.raises(ImportFormatError, match="no test cases"):
        build_run(_system([]), tmp_path)
    sys_ = _system(["a"])
    sys_.cases[0].scores = {}
    _, notes = build_run(sys_, tmp_path)
    assert any("no value" in n for n in notes)
    with pytest.raises(ImportFormatError, match="unknown format"):
        read_systems("csv", tmp_path)


def test_promptfoo_legacy_rows_without_indices(tmp_path: Path) -> None:
    rows = [
        {
            "provider": "openai:gpt-4o-mini",
            "prompt": {"raw": "Say hi to {{name}}", "label": "greet"},
            "vars": {"name": "Ada"},
            "success": True,
            "score": 1,
            "gradingResult": {"namedScores": {"politeness": 0.9}},
            "response": {"output": {"text": "Hi Ada"}, "cached": True},
            "latencyMs": 12,
        },
        {
            "provider": "openai:gpt-4o-mini",
            "prompt": {"raw": "Say hi to {{name}}", "label": "greet"},
            "testCase": {"description": "empty name"},
            "success": False,
            "score": 0,
            "response": {"error": "rate limited"},
        },
        {
            "provider": "openai:gpt-4o-mini",
            "prompt": {"raw": "Greet {{name}} warmly", "label": "warm"},
            "vars": {"name": "Ada"},
            "success": True,
            "score": 1,
            "response": {"output": "Hello Ada!"},
        },
    ]
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(rows))
    systems = read_systems("promptfoo", path)
    assert [s.name for s in systems] == ["openai:gpt-4o-mini · greet", "openai:gpt-4o-mini · warm"]
    run, notes = build_run(systems[0], path)
    first, second = run.results
    assert first.prediction.answer == '{"text": "Hi Ada"}'
    assert first.scores["politeness"].value == 0.9
    assert first.scores["latency_ms"].value is None
    assert first.prediction.cached
    assert second.prediction.error == "rate limited"
    assert second.question == "empty name"
    assert any("errored" in n for n in notes)


def test_table_parsing_edge_cases(tmp_path: Path) -> None:
    semi = tmp_path / "scores.txt"
    semi.write_text("id;f1\na;0.5\nb;0.25\n")
    assert load_runs("table", semi)[0].metadata.metrics == ("f1",)
    bad = tmp_path / "bad.jsonl"
    bad.write_text('{"id": 1}\n{oops}\n')
    with pytest.raises(ImportFormatError, match="invalid JSON line"):
        read_systems("table", bad)
    broken = tmp_path / "bad.json"
    broken.write_text("[{")
    with pytest.raises(ImportFormatError, match="not valid JSON"):
        read_systems("table", broken)
    partial = tmp_path / "partial.csv"
    partial.write_text("id,question,score\na,q1,1\n,q2,0\n")
    run = load_runs("table", partial)[0]
    assert run.results[0].case_id.startswith("q1-")


def test_deepeval_skips_malformed_entries(tmp_path: Path) -> None:
    path = tmp_path / "run.json"
    doc = {
        "testCases": [
            "not a case",
            {"input": "q", "actualOutput": "a", "success": True, "metricsData": [{"score": 1}]},
        ]
    }
    path.write_text(json.dumps(doc))
    run = load_runs("deepeval", path)[0]
    assert run.metadata.metrics == ("pass_rate",)
    assert len(run.results) == 1


def test_system_without_metrics(tmp_path: Path) -> None:
    sys_ = _system(["a"])
    sys_.metrics = []
    with pytest.raises(ImportFormatError, match="no numeric metric"):
        build_run(sys_, tmp_path)


def test_deepeval_results_folder_uses_newest_run(tmp_path: Path) -> None:
    import os
    import shutil

    older = tmp_path / "test_run_20260101_000000.json"
    newer = tmp_path / "test_run_20260102_000000"
    shutil.copy(FIX / "deepeval_test_run.json", older)
    shutil.copy(DE_EXAMPLE / "candidate.json", newer)
    os.utime(older, (1, 1))
    run = load_runs("deepeval", tmp_path)[0]
    assert run.metadata.name == "test_run_20260102_000000"
    assert len(run.results) == 60
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(ImportFormatError, match="no DeepEval test_run"):
        load_runs("deepeval", empty)
    with pytest.raises(ImportFormatError, match="is a directory"):
        load_runs("promptfoo", tmp_path)
    with pytest.raises(ImportFormatError, match="does not exist"):
        load_runs("table", tmp_path / "missing.csv")
