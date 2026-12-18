"""Statistics for small-sample, paired model comparison.

Why these choices (details in docs/METHODOLOGY.md):

* **Paired design.** Both systems answer the *same* cases, so we analyse per-case
  differences ``d_i = cand_i - base_i``. Case difficulty cancels out, which typically
  shrinks the variance by an order of magnitude versus comparing two independent means.
* **BCa bootstrap** confidence intervals (Efron, 1987): second-order accurate, corrects
  for bias and skew — metric distributions on [0, 1] are rarely symmetric.
* **Sign-flip permutation test** for H0: E[d] = 0. Exact under the symmetric-null
  assumption, with no normality requirement; enumerated exactly for n <= 16.
* **Holm–Bonferroni** step-down adjustment when several metrics are gated at once
  (controls family-wise error rate, uniformly more powerful than Bonferroni).
* **Power analysis**: minimum detectable effect for the current n, and the n needed to
  detect a given effect — so "not significant" can be distinguished from "no effect".
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import NormalDist

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
_N = NormalDist()


@dataclass(frozen=True)
class Interval:
    estimate: float
    low: float
    high: float
    level: float

    def contains(self, x: float) -> bool:
        return self.low <= x <= self.high


def _as_array(values: Sequence[float] | FloatArray) -> FloatArray:
    arr = np.asarray(values, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError("expected a 1-D sample")
    if arr.size == 0:
        raise ValueError("empty sample")
    if not np.all(np.isfinite(arr)):
        raise ValueError("sample contains NaN or inf")
    return arr


def bootstrap_ci(
    values: Sequence[float] | FloatArray,
    level: float = 0.95,
    n_resamples: int = 10_000,
    seed: int = 0,
    method: str = "bca",
) -> Interval:
    """Bootstrap CI for the mean (BCa by default, percentile on request/fallback)."""
    x = _as_array(values)
    n = x.size
    est = float(x.mean())
    if n == 1 or np.ptp(x) == 0:
        return Interval(est, est, est, level)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot = x[idx].mean(axis=1)
    alpha = 1 - level

    if method == "percentile":
        lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
        return Interval(est, float(lo), float(hi), level)
    if method != "bca":
        raise ValueError(f"unknown method {method!r}")

    # Bias correction z0: proportion of bootstrap means below the estimate.
    prop = (np.sum(boot < est) + 0.5 * np.sum(boot == est)) / n_resamples
    prop = float(np.clip(prop, 1 / n_resamples, 1 - 1 / n_resamples))
    z0 = _N.inv_cdf(prop)
    # Acceleration a from the jackknife (closed form for the mean).
    jack = (x.sum() - x) / (n - 1)
    diff = jack.mean() - jack
    denom = 6.0 * float(np.sum(diff**2)) ** 1.5
    a = float(np.sum(diff**3)) / denom if denom > 0 else 0.0

    def adjusted(q: float) -> float:
        z = _N.inv_cdf(q)
        return _N.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))

    q_lo, q_hi = adjusted(alpha / 2), adjusted(1 - alpha / 2)
    lo, hi = np.quantile(boot, [q_lo, q_hi])
    return Interval(est, float(lo), float(hi), level)


def sign_flip_test(
    diffs: Sequence[float] | FloatArray,
    n_resamples: int = 20_000,
    seed: int = 0,
    exact_max_n: int = 16,
) -> float:
    """Two-sided paired permutation (sign-flip) p-value for H0: mean(diff) = 0."""
    d = _as_array(diffs)
    d = d[d != 0]  # zero differences carry no sign information
    n = d.size
    if n == 0:
        return 1.0
    observed = abs(d.mean())
    tol = 1e-12 * max(1.0, observed)
    if n <= exact_max_n:
        signs = np.array(list(itertools.product((-1.0, 1.0), repeat=n)))
        stats = np.abs((signs * d).mean(axis=1))
        return float(np.mean(stats >= observed - tol))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_resamples, n))
    stats = np.abs((signs * d).mean(axis=1))
    # +1 correction keeps the Monte-Carlo p-value valid (never exactly 0).
    return float((np.sum(stats >= observed - tol) + 1) / (n_resamples + 1))


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm–Bonferroni adjusted p-values (monotone, capped at 1)."""
    m = len(pvalues)
    order = sorted(range(m), key=lambda i: pvalues[i])
    adjusted = [0.0] * m
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pvalues[i]))
        adjusted[i] = running
    return adjusted


def cohens_dz(diffs: Sequence[float] | FloatArray) -> float:
    """Standardised paired effect size: mean(d) / sd(d)."""
    d = _as_array(diffs)
    if d.size < 2:
        return 0.0
    sd = float(d.std(ddof=1))
    if sd == 0:
        return 0.0 if d.mean() == 0 else math.copysign(math.inf, float(d.mean()))
    return float(d.mean()) / sd


def minimum_detectable_effect(
    sd_diff: float, n: int, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Smallest true mean difference detectable with the given power (normal approx.)."""
    if n < 2:
        return math.inf
    return (_N.inv_cdf(1 - alpha / 2) + _N.inv_cdf(power)) * sd_diff / math.sqrt(n)


def required_sample_size(
    sd_diff: float, effect: float, alpha: float = 0.05, power: float = 0.8
) -> int:
    """Paired cases needed to detect ``effect`` with the given power (normal approx.)."""
    if effect <= 0:
        raise ValueError("effect must be > 0")
    z = _N.inv_cdf(1 - alpha / 2) + _N.inv_cdf(power)
    return max(2, math.ceil((z * sd_diff / effect) ** 2))
