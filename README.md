# sigeval

[![CI](https://github.com/nvikou/sigeval/actions/workflows/ci.yml/badge.svg)](https://github.com/nvikou/sigeval/actions/workflows/ci.yml)
[![Eval gate](https://github.com/nvikou/sigeval/actions/workflows/eval-gate.yml/badge.svg)](https://github.com/nvikou/sigeval/actions/workflows/eval-gate.yml)
[![PyPI](https://img.shields.io/pypi/v/sigeval?logo=pypi&logoColor=white)](https://pypi.org/project/sigeval/)
![Python](https://img.shields.io/badge/python-3.10–3.13-3776AB?logo=python&logoColor=white)
![mypy](https://img.shields.io/badge/mypy-strict-1f5082)
![Ruff](https://img.shields.io/badge/lint-ruff-D7FF64)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/nvikou/sigeval/blob/main/examples/quickstart.ipynb)

**Statistically rigorous evaluation and CI regression gating for LLM and RAG systems.**

A prompt tweak moves your eval score from 0.71 to 0.68. Is that a regression, or noise
from 40 test questions? Most LLM eval tooling prints the two numbers and lets you guess.
`sigeval` answers the question with paired statistics and turns the answer into a
pass/fail check on every pull request.

Keep the eval tool you already use: sigeval **imports promptfoo, DeepEval, Ragas and
lm-evaluation-harness results**, or runs the evaluation itself.

![What the sigeval GitHub Action posts on a pull request](https://raw.githubusercontent.com/nvikou/sigeval/main/docs/assets/pr-comment.png)

<sub>The comment posted on a pull request, here for two real promptfoo runs from
[`examples/promptfoo`](examples/promptfoo): the "+3 points" pass rate is noise at n = 60,
while the drop in conciseness is real. Try it in your browser, no API key needed:
[quickstart notebook](https://colab.research.google.com/github/nvikou/sigeval/blob/main/examples/quickstart.ipynb).</sub>

## What it does

```text
dataset.jsonl ─┐
               ├─► Runner ─► per-case predictions ─► Metrics ─► run.json ─┐
system (YAML) ─┘   async · retries · cache          lexical, RAG,          ├─► paired stats ─► Gate ─► ✅ / ❌ + report
                                                    retrieval, judge, ops  │   BCa CI · sign-flip
                                       baselines/main.json  ───────────────┘   Holm · power
```

* **Evaluates any system.** A Python function (`file.py:func`) or any OpenAI-compatible endpoint
  (OpenAI, vLLM, Ollama, a LiteLLM proxy…), with async concurrency, timeouts, retries using
  full-jitter exponential backoff, and a SQLite cache whose key covers the config, the
  source code and data files you choose to track.
* **Metrics that match RAG failure modes.** Token F1, ROUGE-L, exact match; groundedness and
  citation precision/recall; recall@k, MRR, nDCG@k; latency, cost, error rate; and an
  **LLM judge** with anchored rubrics (correctness, faithfulness, relevance), structured
  output, repair, multi-sample noise estimation, and failures that are *excluded*, never
  silently scored as 0.
* **Stats that hold up with small eval sets.** Paired design, **BCa bootstrap** confidence
  intervals, an exact / Monte-Carlo **sign-flip permutation test**, **Holm–Bonferroni**
  correction across metrics, paired effect size, and **power analysis** (minimum detectable
  effect, required sample size). See [docs/METHODOLOGY.md](docs/METHODOLOGY.md).
* **A gate that separates "worse" from "unproven".** A metric *fails* when it breaks an absolute
  threshold, or when it regresses beyond a tolerance **and** the drop is significant.
  A drop the data cannot tell apart from noise is a *warning*, together with the effect
  size you could actually detect at this sample size. Gains that are only noise are called out too.
* **Works with the tools you have.** `sigeval import` reads promptfoo results, DeepEval test
  runs and any per-case table (Ragas, lm-evaluation-harness, your own CSV). Cases are matched
  by content, errors are excluded rather than scored as zero, and metric directions travel
  with the run. See [docs/IMPORTERS.md](docs/IMPORTERS.md).
* **Reports where reviewers look.** Markdown for PR comments and `$GITHUB_STEP_SUMMARY`,
  a self-contained HTML report (forest plot, per-tag slices, most-regressed cases), and a JSON
  run record with dataset hash, target fingerprint and git SHA for reproducibility.

## Already using promptfoo, DeepEval or Ragas?

Keep running your evals as you do today, then let sigeval decide whether the difference is real:

```bash
pip install sigeval

# promptfoo: one run per provider/prompt found in the file
sigeval import promptfoo results.json -o runs/candidate.json
# DeepEval: the folder set in DEEPEVAL_RESULTS_FOLDER (its latest test_run_*.json is used)
sigeval import deepeval deepeval-results/ -o runs/candidate.json
# Ragas, lm-eval-harness, spreadsheets: one row per case, one numeric column per metric
sigeval import table ragas_scores.csv -o runs/candidate.json

sigeval compare baselines/main.json runs/candidate.json --md report.md
```

In CI, add one step after your existing eval step (details in [GitHub Action](#github-action)):

```yaml
- uses: nvikou/sigeval@v1
  with:
    import: promptfoo                 # or deepeval, table
    results: results.json             # what `promptfoo eval -o results.json` wrote
    baseline: baselines/main.json     # `sigeval import promptfoo ... -o baselines/main.json` on main
```

## Quickstart

```bash
pip install sigeval
```

The fastest way to see everything is the [quickstart notebook](examples/quickstart.ipynb)
([open in Colab](https://colab.research.google.com/github/nvikou/sigeval/blob/main/examples/quickstart.ipynb)):
promptfoo and DeepEval imports, power analysis and a native run, in about five minutes and
without an API key.

To run the offline RAG demo from a clone of this repository:

```bash
pip install -e ".[dev]"
make demo
```

The demo evaluates a small extractive RAG system (BM25 + sentence selection, written in
pure Python in [`examples/rag_demo/toy_rag.py`](examples/rag_demo/toy_rag.py)) on 40
paraphrased questions. It then evaluates a "harmless" pull request that changes three
things: it cuts the context window, drops stemming, and returns two sentences instead of one.

```text
$ sigeval compare runs/baseline.json runs/candidate.json --policy examples/rag_demo/baseline.yaml
 metric          base    cand      Δ   CI                 p (Holm)  status
 token_f1       0.654   0.437  -0.217  [-0.278, -0.139]    0.0004   fail
 rouge_l        0.615   0.416  -0.199  [-0.261, -0.121]    0.0004   fail
 groundedness   1.000   1.000  +0.000  [+0.000, +0.000]    1.0000   pass
 recall_at_k@3  1.000   0.975  -0.025  [-0.125, +0.000]    1.0000   warn
 mrr            1.000   0.963  -0.037  [-0.138, +0.000]    1.0000   warn
 latency_ms    40.480  40.280  -0.200  [-0.676, -0.057]    0.1250   pass
fail token_f1: significant regression of 0.217 (> tolerance 0.02), p_holm=0.0004
warn mrr: drop of 0.037 not significant (p_holm=1.000); minimum detectable effect at n=40 is 0.077
GATE FAILED                                                          (exit code 1)
```

The longer answers cause a large, certain drop in answer quality, so the gate fails. The
retrieval changes lose about 3 points, which is below what 40 questions can detect, so
they are flagged as warnings with the numbers needed to settle them:

```bash
sigeval power runs/baseline.json runs/candidate.json --effect 0.03   # cases needed per metric
```

The HTML report adds a forest plot of every effect with its interval, per-tag slices and the
most regressed cases:

![sigeval HTML report](https://raw.githubusercontent.com/nvikou/sigeval/main/docs/assets/report.png)

## Use it on your own system

**1. A dataset**, one JSON object per line (only `id` and `question` are required):

```json
{"id": "q1", "question": "How is the Tobit model estimated?", "reference": "By maximum likelihood.",
 "relevant_doc_ids": ["tobit", "mle"], "tags": ["econometrics"]}
```

**2. A system under test.** Either a Python function returning a string, a dict, or a `Prediction`:

```python
from sigeval.types import Case, Document, Prediction


def answer(case: Case, top_k: int = 5) -> Prediction:
    docs = my_retriever(case.question, k=top_k)
    text = my_llm(case.question, docs)
    return Prediction(answer=text, retrieved=tuple(Document(id=d.id, text=d.text) for d in docs))
```

Or an OpenAI-compatible endpoint, with no code needed:

```yaml
target:
  kind: openai
  model: gpt-4o-mini
  base_url: "${LLM_BASE_URL:-https://api.openai.com/v1}"   # env interpolation with default
  price_per_1k_input: 0.00015
  price_per_1k_output: 0.0006
```

**3. An experiment file.** See [`examples/rag_demo/baseline.yaml`](examples/rag_demo/baseline.yaml) for every option:

```yaml
name: main
dataset: data/eval.jsonl
target: {kind: python, callable: app/rag.py:answer, params: {top_k: 5}, watch: [app/prompts.yaml]}
metrics:
  - token_f1
  - groundedness
  - {name: recall_at_k, k: 5}
  - {name: llm_judge, rubric: faithfulness, model: gpt-4o-mini, samples: 3}
gate:
  default_max_regression: 0.02
  metrics:
    groundedness: {min: 0.9}
    llm_judge@faithfulness: {max_regression: 0.03}
```

```bash
sigeval run eval.yaml -o baselines/main.json                 # on main
sigeval run eval.yaml -o runs/pr.json --set target.params.top_k=3
sigeval compare baselines/main.json runs/pr.json --policy eval.yaml --html report.html
```

## GitHub Action

Add the gate to any repository in a few lines. The action either **runs** your evaluation
with sigeval, or **imports** the results your existing tool produced earlier in the job.

```yaml
# .github/workflows/eval.yml — sigeval runs the evaluation
on: pull_request
permissions: {contents: read, pull-requests: write}
jobs:
  eval:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: nvikou/sigeval@v1
        with:
          config: eval.yaml                  # dataset, system, metrics, gate
          baseline: baselines/main.json      # committed reference run
          install: -r requirements.txt       # your system's dependencies
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}   # only if a target or judge needs it
```

```yaml
# promptfoo runs the evaluation, sigeval judges it
    steps:
      - uses: actions/checkout@v4
      - run: npx promptfoo@latest eval -c promptfooconfig.yaml -o results.json
        env:
          OPENAI_API_KEY: ${{ secrets.OPENAI_API_KEY }}
          PROMPTFOO_FAILED_TEST_EXIT_CODE: 0   # failed tests are data; sigeval decides
      - uses: nvikou/sigeval@v1
        with:
          import: promptfoo
          results: results.json
          import-args: --tag-field topic     # optional: per-topic slices
          baseline: baselines/main.json
          policy: sigeval-gate.yaml          # optional: per-metric rules
```

On every pull request, the action compares the candidate with the baseline, posts the report
as a sticky comment and uploads the HTML report as an artifact. The check fails only when the
gate fails.

| Input | Default | Description |
|---|---|---|
| `baseline` | required | Baseline run JSON |
| `config` | | Experiment YAML, to let sigeval run the evaluation |
| `import` | | `promptfoo`, `deepeval` or `table`, to import the candidate instead |
| `results` | | With `import`: the tool's results file |
| `import-args` | | With `import`: extra `sigeval import` options (space-separated) |
| `candidate` | | An existing candidate run JSON (skips evaluation) |
| `policy` | `config` | YAML containing the `gate:` section (built-in defaults otherwise) |
| `set` | | With `config`: overrides, one `key=value` per line |
| `install` | | Extra `pip install` arguments |
| `python-version` | `3.12` | Python version |
| `comment` | `true` | Post the sticky PR comment |
| `fail-on-regression` | `true` | Fail the step when the gate fails |
| `report-dir` | `sigeval-report` | Output folder |

The action has one output, `passed` (`"true"` / `"false"`). To refresh the baseline after
merging, regenerate it on `main` (`sigeval run eval.yaml -o baselines/main.json`, or
`sigeval import ... -o baselines/main.json`) and commit the file.

Without a policy, every score in [0, 1] is gated with a tolerance of 0.02; latency and cost
are reported, and gated only when you give them a rule (a tolerance of 0.02 means nothing
in milliseconds):

```yaml
# sigeval-gate.yaml
gate:
  alpha: 0.05
  default_max_regression: 0.02
  metrics:
    correctness: {min: 0.8}
    pass_rate: {max_regression: 0.05}
    latency_ms: {max_regression: 100}
```

## CI integration in this repository

[`.github/workflows/eval-gate.yml`](.github/workflows/eval-gate.yml) applies the action to this repository itself.
On every PR it re-evaluates the system, compares it against the baseline committed on `main`,
posts the Markdown report as a sticky PR comment, uploads the HTML report as an artifact, and
fails the check if the gate fails. A second job runs the known-bad candidate and asserts that
the gate **catches** it, which makes it a test of the gate itself. A third job does the same in
import mode, from the promptfoo example.

## Extending

```python
from sigeval.metrics import Metric, register
from sigeval.types import Case, MetricScore, Prediction


@register
class AnswerLength(Metric):
    name = "answer_length"
    higher_is_better = False
    bounded = False

    async def score(self, case: Case, pred: Prediction) -> MetricScore:
        return MetricScore(value=float(len(pred.answer.split())))
```

Return `MetricScore(value=None)` when a metric does not apply to a case: it is excluded from
the analysis, not counted as zero. New targets subclass `sigeval.targets.Target` and raise
`RetryableError` for transient failures. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## CLI

| Command | Purpose |
|---|---|
| `sigeval run CONFIG [--set k=v] [-o out.json]` | Evaluate and write per-case results |
| `sigeval import FORMAT FILE [-o out.json] [--system S]` | Import promptfoo / DeepEval / table results |
| `sigeval compare BASE CAND [--policy] [--md] [--html]` | Paired comparison + gate (exit 1 on failure) |
| `sigeval power BASE CAND --effect 0.02` | Cases needed to detect an effect |
| `sigeval summary RUN` | Means with bootstrap CIs for one run |
| `sigeval validate DATASET` | Line-precise dataset validation |
| `sigeval metrics` | List available metrics |

## Engineering

* `src/` layout, fully typed: `mypy --strict` passes with no errors, and the package ships `py.typed`.
* 144 tests and about 97 % branch coverage, including **statistical calibration tests**: BCa
  coverage on skewed data, and type-I error control of the permutation test under the null.
* HTTP layers are tested against `httpx.MockTransport`, so there are no network calls in tests.
* Importers are tested on **real output files** produced by promptfoo 0.128 and DeepEval 4.3,
  including errors, metric failures, legacy row shapes and reordered tests.
* CI covers Python 3.10–3.13, ruff, mypy, a Docker image build, and a self-test of the GitHub Action.
* Releases are published to PyPI through Trusted Publishing (OIDC, no stored token), after a
  tag/version check, `twine check` and a wheel smoke test. The major tag `v1` then moves automatically.
* No secrets in artifacts: API keys are read from the environment and kept out of fingerprints and run files.

```text
src/sigeval/
├── types.py          # frozen pydantic data model (Case, Prediction, RunResult…)
├── dataset.py        # JSONL loading with line-precise errors
├── targets/          # python callable · OpenAI-compatible endpoint
├── metrics/          # lexical · grounding · retrieval · operational · llm judge
├── runner.py         # async runner: concurrency, timeouts, retries, cache
├── cache.py          # SQLite prediction cache
├── stats.py          # BCa bootstrap, sign-flip test, Holm, power
├── compare.py        # paired comparison, slices, worst cases
├── gate.py           # pass / warn / fail policy
├── importers/        # promptfoo · DeepEval · CSV/JSONL tables
├── report/           # Markdown + self-contained HTML
└── cli.py            # Typer CLI
```

## Limitations

* `groundedness` is a **lexical** proxy. It catches fabricated content, but it misses
  unsupported paraphrases. Use `llm_judge` with the `faithfulness` rubric for abstractive systems.
* Per-tag slices are exploratory. They are not corrected for multiple comparisons, and the
  gate does not use them.
* The permutation test assumes exchangeable signs under the null (paired, symmetric
  differences). This is a weaker assumption than the normality behind a paired t-test, but it is still an assumption.

## Roadmap

* Pairwise LLM judging with position swapping to cancel position bias
* Clustered bootstrap for datasets with several questions per source document
* Sequential testing, to stop an expensive eval early once the result is clear
* Importers for Inspect AI and OpenAI Evals logs; exporters for Langfuse / Phoenix traces

## License

MIT © nvikou
