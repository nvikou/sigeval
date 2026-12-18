# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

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
