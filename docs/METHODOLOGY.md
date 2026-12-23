# Statistical methodology

This document explains how `sigeval` decides whether a change to an LLM system is a
regression, and why each choice was made. Code: [`src/sigeval/stats.py`](../src/sigeval/stats.py),
[`compare.py`](../src/sigeval/compare.py), [`gate.py`](../src/sigeval/gate.py).

## 1. The problem

Eval sets for LLM applications are small. Typical sizes are 30–300 cases, because every case
needs a curated reference or relevance labels. Per-case scores are bounded, skewed and often
discrete (0/1 retrieval hits, 1–5 judge scores). Comparing two means read off a dashboard
mixes up three things:

* **sampling noise**: a different 40 questions would give a different number;
* **case difficulty**: some questions are hard for every system;
* **the actual effect** of the change.

## 2. Paired design

The baseline and the candidate answer **the same cases**, so we analyse per-case
differences

$$d_i = s^{\text{cand}}_i - s^{\text{base}}_i, \qquad i \in \mathcal{C}_{\text{base}} \cap \mathcal{C}_{\text{cand}}$$

where each $\mathcal{C}$ is the set of cases on which the metric is defined (`value is not None`).
Case difficulty is shared by both terms and cancels:
$\operatorname{Var}(\bar d) = (\sigma_b^2 + \sigma_c^2 - 2\rho\sigma_b\sigma_c)/n$. Scores of
two systems on the same question are usually strongly correlated ($\rho \gg 0$), so the paired
variance is smaller than the unpaired one. On the demo, the token-F1 scores of the two
systems have a correlation of about 0.45, and the paired standard error is about 23 % smaller
than an unpaired comparison of the same data would give. The gain grows as the systems
become more similar, which is exactly the case for small, incremental changes.

Failed predictions (target errors after retries) are **scored**, as an empty answer, and not
dropped. Dropping them would make a system look better precisely when it breaks. Undefined
values (a reference-based metric on a case without a reference, or a judge that failed) are
excluded, and the comparison reports the number of pairs actually used.

## 3. Confidence intervals: BCa bootstrap

For each metric we report $\bar d$ with a bias-corrected and accelerated (BCa) bootstrap
interval (Efron, 1987). The bootstrap distribution of the mean is built from $B$ resamples
(10,000 by default, with a fixed seed so reports are reproducible). Instead of reading off the
$\alpha/2$ and $1-\alpha/2$ quantiles directly, BCa uses the adjusted levels

$$\alpha_{1,2} = \Phi\!\left(z_0 + \frac{z_0 + z_{\alpha/2,\,1-\alpha/2}}{1 - a\,(z_0 + z_{\alpha/2,\,1-\alpha/2})}\right)$$

* $z_0 = \Phi^{-1}\big(\#\{\bar d^{*} < \bar d\}/B\big)$ corrects median bias (ties count as ½);
* $a$, the acceleration, comes from the jackknife:
  $a = \sum (\bar\theta_{(\cdot)} - \theta_{(i)})^3 / \big(6\,[\sum (\bar\theta_{(\cdot)} - \theta_{(i)})^2]^{3/2}\big)$.

BCa is second-order accurate and respects skewness, which matters for metrics bounded at 0 and 1.
The test suite checks the coverage empirically: nominal 90 % intervals on exponential samples
of size 40 must cover the true mean between 84 % and 95 % of the time.

## 4. Hypothesis test: paired sign-flip permutation test

$H_0$: the change has no effect, so each $d_i$ is symmetric around 0 and its sign is
exchangeable. Under $H_0$, every assignment of signs to the $|d_i|$ is equally likely. The
two-sided p-value is

$$p = \Pr_{\varepsilon \sim \{\pm 1\}^n}\!\left(\Big|\tfrac{1}{n}\textstyle\sum \varepsilon_i |d_i|\Big| \ge |\bar d|\right).$$

* Zero differences carry no sign information and are removed. This does not change the test,
  because they add nothing to the sum.
* For $n \le 16$ non-zero differences, all $2^n$ sign patterns are enumerated, so the p-value is **exact**.
* Otherwise a Monte Carlo estimate with $B$ draws uses $(k+1)/(B+1)$, which keeps the test
  valid: the p-value is never 0, and the rejection rate under $H_0$ stays at or below $\alpha$.
  The test suite checks type-I error control over 400 simulated null comparisons.

**Why not a paired t-test?** It assumes approximately normal differences. With 0/1 retrieval
hits or 5-level judge scores and $n = 40$, that assumption is hard to defend. The permutation
test needs only symmetry under the null.

**Why not decide from the bootstrap interval?** With very sparse differences (for example only 3
of 40 cases change), the percentile and BCa bootstrap can produce intervals that exclude 0 even
though 3 changes cannot be statistically meaningful. The exact sign-flip test gets this case
right ($p = 2/2^3 = 0.25$). `sigeval` therefore reports the interval as a description of
effect size, and **makes decisions with the permutation p-value**. You can see this in the
demo: the `recall_at_k@3` interval touches 0 while $p_{\text{Holm}} = 1$.

## 5. Multiple metrics: Holm–Bonferroni

Gating on $m$ metrics at level $\alpha$ each inflates the chance of at least one false alarm
to as much as $1-(1-\alpha)^m$ ($\approx 34\%$ for $m = 8$). `sigeval` uses Holm's step-down
procedure: sort the p-values in increasing order, set
$\tilde p_{(j)} = \max_{k \le j} \min\{1, (m-k+1)\,p_{(k)}\}$, and reject when $\tilde p < \alpha$. This
controls the family-wise error rate under any dependence between metrics, and it is uniformly
more powerful than plain Bonferroni.

## 6. The gate

For each gated metric, with tolerance $\tau$ (in metric units) and "improvement" defined as
$+\bar d$ for higher-is-better metrics and $-\bar d$ otherwise:

| Condition | Status |
|---|---|
| absolute threshold violated (`min` / `max` on the candidate mean) | **fail** |
| $-\text{improvement} > \tau$ and $\tilde p < \alpha$ | **fail** (real regression) |
| $-\text{improvement} > \tau$ and $\tilde p \ge \alpha$ | **warn** (cannot be told apart from noise) |
| $\text{improvement} > \tau$ and $\tilde p < \alpha$ | **improved** |
| otherwise | **pass** |

The tolerance encodes **practical significance**. With enough cases, a 0.2 ms latency change
can be statistically significant and still irrelevant. The gate also fails when the
candidate's error rate exceeds `max_error_rate`. `strict: true` treats warnings as failures, for
release branches.

**Which metrics are gated.** The metrics listed under `gate.metrics`; when none is listed, every
*bounded* metric (scores in $[0, 1]$) with the default tolerance. Unbounded metrics such as
latency or cost are reported but need an explicit rule, because a tolerance expressed in score
units has no meaning in milliseconds or dollars.

The report also lists improvements larger than 0.01 that are **not** significant, with the
minimum detectable effect: a "+3 points" headline that the data cannot support is as
misleading as an unproven regression.

## 7. Power: what a "warn" means

A non-significant drop from a small eval set is weak evidence that nothing changed. For every
metric, the report gives the **minimum detectable effect** at the current $n$, using a normal
approximation with the observed paired standard deviation $s_d$:

$$\text{MDE} = \big(z_{1-\alpha/2} + z_{1-\beta}\big)\, s_d / \sqrt{n}, \qquad n_{\text{req}}(\delta) = \left\lceil \big((z_{1-\alpha/2} + z_{1-\beta})\, s_d / \delta\big)^2 \right\rceil.$$

`sigeval power` prints $n_{\text{req}}$ for the effect you care about. It turns
"collect more test cases" into a concrete number.

## 8. LLM judges as noisy instruments

* Each score level has an anchored description, and the judge gives its reasoning before the
  score (JSON output). Both practices are known to improve agreement with human raters.
* With `samples: k`, the judge is queried $k$ times at a non-zero temperature, and the
  per-case standard deviation (`judge_sd`) is stored. If the judge's noise is of the same size
  as the effect you are measuring, the judge needs more samples or a better rubric before its
  verdict can be trusted.
* Judge failures are excluded, never counted as zero, and they appear in the per-case details.

## 9. Known limitations

* **Clustered cases.** If several questions come from the same source document, cases are not
  independent and the intervals are too narrow. A cluster bootstrap is on the roadmap.
* **Slices.** Per-tag differences are descriptive only. They are not corrected for multiple
  comparisons, and they are not part of the gate decision.
* **Normal approximation** in the power formulas. It is adequate for planning, but it is not exact for small $n$.

## References

* Efron, B. (1987). Better bootstrap confidence intervals. *JASA*, 82(397).
* Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scand. J. Statist.*, 6(2).
* Good, P. (2005). *Permutation, Parametric, and Bootstrap Tests of Hypotheses*. Springer.
* Phipson, B. & Smyth, G. (2010). Permutation p-values should never be zero. *Stat. Appl. Genet. Mol. Biol.*, 9(1).
* Zheng, L. et al. (2023). Judging LLM-as-a-judge with MT-Bench and Chatbot Arena. *NeurIPS*.
