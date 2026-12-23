# promptfoo example

Two versions of a small Q&A assistant, evaluated with promptfoo on the same 60 questions:

* `baseline` answers tersely;
* `candidate` uses a "friendlier" system prompt. It fixes five answers, breaks three others,
  and adds a preamble ("Great question! The answer is …").

`results/baseline.json` and `results/candidate.json` are the unmodified output of
`promptfoo eval -o …` (promptfoo 0.128), except for the local `basePath`. The provider in
`provider.js` is a deterministic stand-in for an LLM, so the example runs offline.

```bash
sigeval import promptfoo results/baseline.json  -o runs/baseline.json  --tag-field topic
sigeval import promptfoo results/candidate.json -o runs/candidate.json --tag-field topic
sigeval compare runs/baseline.json runs/candidate.json
sigeval power runs/baseline.json runs/candidate.json --effect 0.03
```

What sigeval finds:

| Metric | Change | Verdict |
|---|---|---|
| `pass_rate` | 78.3 % → 81.7 % (+3.3 points) | not significant: 95 % CI from −5 to +13 points |
| `conciseness` | 1.000 → 0.845 | significant regression: the gate fails |
| `latency_ms` | 301 → 344 ms | significant, reported (gated only with a rule) |

Detecting a 3-point change in pass rate with 80 % power would take about 1,170 questions.

To regenerate the results (Node.js 20+):

```bash
npx promptfoo@latest eval --filter-providers baseline  -o results/baseline.json
npx promptfoo@latest eval --filter-providers candidate -o results/candidate.json
```
