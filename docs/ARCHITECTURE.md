# Architecture

```mermaid
flowchart LR
    D[dataset.jsonl] --> L[load_dataset<br/>validation, hash]
    C[experiment.yaml<br/>env interpolation, --set] --> CFG[ExperimentConfig]
    CFG --> T[Target<br/>python / openai]
    CFG --> M[Metrics registry]
    L --> R[Runner<br/>semaphore · timeout · retries]
    T --> R
    K[(SQLite cache)] <--> R
    M --> R
    R --> RUN[RunResult JSON<br/>per-case scores + metadata]
    X[promptfoo · DeepEval · CSV/JSONL] --> IMP[importers<br/>build_run]
    IMP --> RUN
    B[baseline RunResult] --> CMP[compare<br/>paired stats]
    RUN --> CMP
    CMP --> G[Gate policy]
    G --> REP[Markdown · HTML · exit code]
```

## Design decisions

**Per-case results are the source of truth.** A run stores every prediction and every
per-case score, never only aggregates. All statistics (intervals, tests, slices, worst cases)
are computed afterwards, from the two run files. This means:

* a baseline can be committed once and re-analysed with new statistics later;
* comparing runs does not require re-running either system;
* reports can be rebuilt without network access or API keys.

**Frozen pydantic models at module boundaries.** `Case`, `Prediction`, `RunResult` and the
other models are immutable and serialise to JSON losslessly. Run metadata includes the dataset
hash, the target config and fingerprint, the git SHA, the sigeval version, and the direction
and boundedness of every metric. A report built months later still knows that lower latency is better.

**Cache key = target fingerprint × case fingerprint.** The target fingerprint hashes its full
config, the source file of a `file.py:func` callable, and any files listed in `watch`
(prompts, corpora). Changing any of these invalidates exactly the predictions it affects. Only
successful predictions are cached, so transient failures are always retried. Cache hits are
excluded from the `latency_ms` metric.

**Errors are data.** A target exception becomes a `Prediction` with `error=...`, and the run
continues. A failure in a metric becomes `MetricScore(value=None, detail={"metric_error": ...})`.
One bad case never aborts a 500-case run, and the error rate is gated explicitly.

**Retry semantics belong to the target.** Targets raise `RetryableError` for transient
conditions (HTTP 408/409/425/429/5xx, transport errors). The runner retries those, and timeouts,
with full-jitter exponential backoff. Any other exception is treated as permanent.

**Metric ids vs names.** `recall_at_k` is a metric *name*; `recall_at_k@3` is an *id*.
Only the parameters listed in `id_params` and explicitly set by the user become part of the id,
and `{"name": ..., "id": "my_id"}` overrides it. This keeps gate configs readable and lets
the same metric appear more than once with different settings (for example two judge rubrics).

### Importers produce ordinary runs

`sigeval import` does not add a second code path to the statistics: each importer only parses
its tool's file into neutral `ExternalSystem` / `ExternalCase` objects, and one function,
`importers.base.build_run`, turns them into a regular `RunResult`. That function owns the rules
that make two imported runs comparable — content-based case ids (so reordered tests still pair
up), errors excluded instead of scored as zero, and metric direction and bounds stored in
`metric_info` — so `compare`, the gate and the reports work unchanged, and a new importer is a
parser of a few dozen lines.

## Extension points

| To add… | Subclass / call | Notes |
|---|---|---|
| a metric | `sigeval.metrics.Metric` + `@register` | async `score()`; return `None` when undefined |
| a target | `sigeval.targets.Target` | include every output-affecting setting in `config` |
| a target kind in YAML | `sigeval.targets._KINDS` | one line |
| an importer | a `read(path, options) -> list[ExternalSystem]` function in `sigeval.importers.FORMATS` | `build_run` applies case ids, error handling and metric metadata |
| a report format | consume `Comparison` + `GateResult` | both are plain dataclasses |
