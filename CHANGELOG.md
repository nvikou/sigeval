# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [0.2.0] - 2026-12-23

### Added
- `sigeval import`: turn **promptfoo** results (JSON or JSONL), **DeepEval** test runs and any
  per-case **table** (CSV, TSV, JSONL, JSON — Ragas, lm-evaluation-harness, spreadsheets) into
  sigeval runs. Cases are matched by content so reordered or re-exported tests still pair up;
  errored cases are excluded and counted in the error rate; DeepEval metric directions are read
  from the success flags; a file with several promptfoo providers yields one run per provider.
- Python API: `sigeval.importers.load_runs`.
- GitHub Action: `import`, `results`, `import-args` and `candidate` inputs, so the gate can judge
  results produced by another tool earlier in the job; `config` is no longer required.
- Reports list improvements that are **not** significant ("Looks better, but is not
  significant"), with the minimum detectable effect.
- Examples with real promptfoo and DeepEval outputs, a quickstart notebook that runs in Colab
  without an API key, docs/IMPORTERS.md, and a self-test of the action in import mode.

### Changed
- Without per-metric rules, the gate now checks bounded metrics only. Latency and cost are
  still reported and are gated as soon as they have a rule: a default tolerance of 0.02 is
  meaningful for scores in [0, 1], not for milliseconds or dollars.
- `sigeval power` skips unbounded metrics, for the same reason.
- Tiny values (per-call costs) are printed in scientific notation instead of `0.000`.

## [0.1.0] - 2026-12-18

### Added
- Async evaluation runner with bounded concurrency, timeouts, full-jitter retries and a SQLite
  prediction cache keyed by target config, source code and watched files.
- Targets: Python callables (`module:func` or `file.py:func`, sync or async) and
  OpenAI-compatible chat endpoints with token usage and cost accounting.
- Metrics: exact match, token F1, ROUGE-L, groundedness, citation precision/recall,
  recall@k, MRR, nDCG@k, latency, cost, error rate, and a rubric-based LLM judge.
- Paired statistics: BCa bootstrap intervals, an exact / Monte Carlo sign-flip permutation
  test, Holm–Bonferroni correction, paired effect size, minimum detectable effect and
  sample-size planning.
- A quality gate with absolute thresholds, tolerance-aware significant-regression checks,
  warnings for underpowered drops, strict mode, and an error-rate check.
- Markdown (PR comment / job summary) and self-contained HTML reports with a forest plot,
  per-tag slices and the most regressed cases.
- CLI: `run`, `compare`, `power`, `summary`, `validate`, `metrics`.
- Composite GitHub Action (`uses: nvikou/sigeval@v1`) with a sticky PR comment, an HTML report
  artifact and a `passed` output, plus a release workflow that publishes to PyPI via Trusted
  Publishing and moves the major tag.
- Offline RAG demo, CI workflows (tests on 3.10–3.13, mypy strict, Docker, eval gate with a
  self-test), and the methodology and architecture docs.

[0.2.0]: https://github.com/nvikou/sigeval/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/nvikou/sigeval/releases/tag/v0.1.0
