# DeepEval example

Two DeepEval test runs of a Q&A assistant on the same 60 questions; the candidate is a
retrieval fix that also changes the answer template ("The answer is …").

`results/*.json` are the `test_run_*.json` files written by DeepEval 4.3 with
`DEEPEVAL_RESULTS_FOLDER` set. `generate.py` produces them with three **offline** metrics, so
the example needs no API key; GEval, AnswerRelevancy, Faithfulness and the other LLM-judged
metrics are imported in exactly the same way.

```bash
sigeval import deepeval results/baseline.json  -o runs/baseline.json
sigeval import deepeval results/candidate.json -o runs/candidate.json
sigeval compare runs/baseline.json runs/candidate.json
```

| Metric | Change | Verdict |
|---|---|---|
| `answer_correctness` | 0.783 → 0.933 | significant improvement |
| `unsupported_words` (lower is better) | 0.217 → 0.504 | significant regression: the gate fails |
| `pass_rate` | 0.783 → 0.617 | not significant (warning) |

`unsupported_words` is detected as lower-is-better from DeepEval's own success flags
(`score <= threshold`), with no configuration.

To regenerate: `pip install deepeval && python generate.py baseline && python generate.py candidate`.
