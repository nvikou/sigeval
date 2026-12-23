# Importing results from other tools

`sigeval import` turns the output of another evaluation tool into a sigeval run. You keep the
tool you already use to *run* your evals; sigeval tells you whether the difference between two
of its runs is real, and gates your pull requests on it.

```bash
sigeval import FORMAT FILE [-o OUT] [options]
sigeval compare baselines/main.json runs/candidate.json
```

| Format | Reads | Typical source |
|---|---|---|
| `promptfoo` | `promptfoo eval -o results.json` (or `.jsonl`) | promptfoo CLI or CI |
| `deepeval` | `test_run_*.json`, `.deepeval/.latest_test_run.json` | `evaluate()` or `deepeval test run` |
| `table` | `.csv`, `.tsv`, `.jsonl`, `.json` | Ragas, lm-evaluation-harness, notebooks, spreadsheets |

The same rules apply to every format:

* **Cases are matched by content.** A case id is derived from the case's input (promptfoo
  `vars`, DeepEval `input`, the table's question), for example
  `what-is-the-capital-of-australia-5eb412`. Reordering tests, adding new ones, or exporting
  on another day does not break the pairing; only cases present in both runs are compared.
* **Errors are excluded, never scored.** A case where the system failed (a provider error, a
  timeout) has no scores and counts towards the error rate, which the gate checks separately
  (`max_error_rate`, 5 % by default). Scoring errors as zero would mix reliability with quality.
* **Metric metadata travels with the run.** Each metric records its original name, whether
  higher is better and whether it lies in [0, 1], so reports and gates work without the
  original tool installed.

## promptfoo

```bash
npx promptfoo eval -o results.json
sigeval import promptfoo results.json -o runs/candidate.json
```

Every **(prompt, provider)** pair in the file is a separate system. With one system, `-o`
names the run file. With several, either pick one with `--system` (provider label or id, prompt
label, or index) or give a directory to write one run per system:

```bash
sigeval import promptfoo results.json -o runs/            # runs/gpt-4o-mini.json, runs/claude.json…
sigeval import promptfoo results.json --system gpt-4o-mini -o runs/candidate.json
sigeval compare runs/gpt-4o-mini.json runs/claude.json     # two providers, same tests
```

| Metric id | Value per case |
|---|---|
| `pass_rate` | 1 if the test passed all its assertions, else 0 |
| `score` | promptfoo's weighted assertion score |
| one per **named metric** | `metric: correctness` on an assertion becomes `correctness` |
| `latency_ms`, `cost_usd` | as recorded by promptfoo (cached responses have no latency) |

Name your metrics in promptfoo (`metric:` on assertions): sigeval then tests each one
separately. Prefer graded assertions (scores between 0 and 1) to pure pass/fail where you can:
they need far fewer cases to detect the same change (see `sigeval power`).

Rows with `failureReason: 2` (an error, not a failed assertion) are imported as errors.
Test metadata can become tags for per-slice breakdowns: `--tag-field topic` reads
`metadata.topic` (or the `topic` var); `metadata.tags` lists are always kept.

## DeepEval

DeepEval saves each test run as JSON when `DEEPEVAL_RESULTS_FOLDER` is set:

```bash
export DEEPEVAL_RESULTS_FOLDER=./deepeval-results
deepeval test run test_app.py            # or a script calling evaluate()
sigeval import deepeval deepeval-results/test_run_20261222_101500.json -o runs/candidate.json
```

`.deepeval/.latest_test_run.json` and `.deepeval/.latest_run_full.json` are accepted as well, and
so is the results folder itself, in which case its most recent `test_run_*` file is used:

```bash
sigeval import deepeval deepeval-results/ -o runs/candidate.json
```

| Metric id | Value per case |
|---|---|
| one per metric | `Answer Relevancy` becomes `answer_relevancy`, `Correctness [GEval]` becomes `correctness_geval` |
| `pass_rate` | the test case's overall success (all metrics passed) |
| `latency_ms`, `cost_usd` | from `completion_time` (seconds) and `token_cost`, when you set them |

**Direction is read from the data.** DeepEval marks a case successful when `score >= threshold`
for most metrics, but `score <= threshold` for metrics such as Bias, Toxicity or Hallucination.
sigeval checks which rule matches the success flags and sets the direction accordingly; when the
flags cannot tell (every score equals its threshold), known names decide, and you can always
override with `--lower-is-better NAME`.

A metric that raised an error during evaluation is excluded for that case only: the system's
answer itself was fine. Conversational test cases are not imported yet (the importer says so).

The run is named after the file (`test_run_20261222_101500`); use `--name` for something
readable.

## Tables: Ragas, lm-evaluation-harness, your own data

Any table with one row per case and one numeric column per metric:

```python
# Ragas
result = evaluate(dataset, metrics=[faithfulness, answer_relevancy])
result.to_pandas().to_csv("ragas.csv", index=False)
```

```bash
sigeval import table ragas.csv -o runs/candidate.json
# lm-evaluation-harness, run with --log_samples
sigeval import table samples_arc_easy_2026-12-22.jsonl --metrics acc,acc_norm -o runs/candidate.json
```

| Column role | Detection (override) |
|---|---|
| case id | first of `id`, `case_id`, `test_id`, `question_id`, `sample_id`, `doc_id` (`--id-column`); without one, cases are matched by question |
| question | `question`, `user_input`, `input`, `query`, `prompt` (`--question-column`) |
| answer | `answer`, `response`, `output`, `actual_output`, `prediction` (`--answer-column`) |
| metrics | every column whose non-empty values are all numeric or boolean, except ids and label-like names such as `target` (`--metrics`) |
| error | a non-empty `error` column marks the case as errored |

Empty cells, `NaN` and `null` are missing values (the case is excluded for that metric). All
metrics are higher-is-better unless listed in `--lower-is-better`; columns named `latency_ms` and
`cost_usd` are lower-is-better automatically.

## Options

| Option | Purpose |
|---|---|
| `-o, --out` | Run file, or a directory (one run per system) |
| `--system` | Import one system only (promptfoo) |
| `--name` | Run name shown in reports (one system only) |
| `--case-id auto\|input\|name\|index` | How cases are matched across runs (see below) |
| `--tag-field F` | Metadata field, var or column to use as tags (repeatable) |
| `--lower-is-better M` | Metric(s) where lower is better (repeatable or comma-separated) |
| `--metrics a,b` | Keep only these metrics |
| `--id-column`, `--question-column`, `--answer-column` | Table column roles |

`--case-id`: `input` (by content) is the default for promptfoo and DeepEval; `name` uses the
tool's own case name (promptfoo `description`, DeepEval `name`, the table's id column, which is
the default for tables that have one); `index` uses the position in the file, which is only
safe when both runs list exactly the same tests in the same order. Two cases with the same
input are numbered in order of appearance (`id~2`), and the importer warns about it.

## From Python

```python
from sigeval.compare import compare
from sigeval.gate import GatePolicy, evaluate_gate
from sigeval.importers import ImportOptions, load_runs

opts = ImportOptions(tag_fields=("topic",))
base = load_runs("promptfoo", "baseline.json", opts)[0]
cand = load_runs("promptfoo", "candidate.json", opts)[0]
cmp = compare(base, cand)
print(evaluate_gate(cmp, GatePolicy()).passed)
```

## In GitHub Actions

Run your tool as usual, then let the action import and judge its output. promptfoo exits with
code 100 when any test fails; set `PROMPTFOO_FAILED_TEST_EXIT_CODE: 0` so that failed tests are
treated as data and sigeval decides whether the pull request is worse:

```yaml
on: pull_request
permissions: {contents: read, pull-requests: write}
jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - run: npx promptfoo@latest eval -o results.json
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
          PROMPTFOO_FAILED_TEST_EXIT_CODE: 0
      - uses: nvikou/sigeval@v1
        with:
          import: promptfoo
          results: results.json
          import-args: --system candidate --tag-field topic
          baseline: baselines/main.json
```

With DeepEval, set `DEEPEVAL_RESULTS_FOLDER` in the test step and give that folder as
`results`: the most recent test run in it is imported.

```yaml
      - run: deepeval test run tests/test_llm_app.py
        env:
          DEEPEVAL_RESULTS_FOLDER: deepeval-results
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
        continue-on-error: true            # failing test cases are data; sigeval decides
      - uses: nvikou/sigeval@v1
        with:
          import: deepeval
          results: deepeval-results
          baseline: baselines/main.json
```

## Keeping a baseline

The baseline is just a run file committed to the repository. Regenerate it on `main` after a
change you accept, with the same tool and the same tests:

```bash
npx promptfoo eval -o results.json
sigeval import promptfoo results.json --name main -o baselines/main.json
git add baselines/main.json && git commit -m "Refresh eval baseline"
```

If the test set changes, only the cases present in both runs are compared, and the report
warns that the datasets differ.
