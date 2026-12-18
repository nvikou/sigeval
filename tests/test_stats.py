from __future__ import annotations

import math

import numpy as np
import pytest

from sigeval import stats


class TestBootstrap:
    def test_interval_contains_estimate(self, rng: np.random.Generator) -> None:
        x = rng.beta(2, 5, size=50)
        ci = stats.bootstrap_ci(x, seed=1)
        assert ci.low < ci.estimate < ci.high
        assert ci.estimate == pytest.approx(x.mean())

    def test_degenerate_sample(self) -> None:
        ci = stats.bootstrap_ci([0.5] * 10)
        assert (ci.low, ci.estimate, ci.high) == (0.5, 0.5, 0.5)

    def test_seed_reproducible(self, rng: np.random.Generator) -> None:
        x = rng.normal(size=30)
        assert stats.bootstrap_ci(x, seed=3) == stats.bootstrap_ci(x, seed=3)

    def test_percentile_method(self, rng: np.random.Generator) -> None:
        x = rng.normal(size=40)
        ci = stats.bootstrap_ci(x, method="percentile")
        assert ci.low < x.mean() < ci.high

    @pytest.mark.parametrize("bad", [[], [float("nan"), 1.0], [[1.0, 2.0]]])
    def test_rejects_bad_input(self, bad: list[object]) -> None:
        with pytest.raises(ValueError):  # noqa: PT011
            stats.bootstrap_ci(bad)  # type: ignore[arg-type]

    def test_unknown_method(self) -> None:
        with pytest.raises(ValueError, match="unknown method"):
            stats.bootstrap_ci([1.0, 2.0, 3.0], method="nope")

    @pytest.mark.slow
    def test_bca_coverage_on_skewed_data(self) -> None:
        """Nominal 90 % BCa intervals cover the true mean ~90 % of the time."""
        rng = np.random.default_rng(0)
        true_mean, hits, sims = 1.0, 0, 400
        for s in range(sims):
            x = rng.exponential(true_mean, size=40)
            hits += stats.bootstrap_ci(x, level=0.9, n_resamples=2000, seed=s).contains(true_mean)
        assert 0.84 <= hits / sims <= 0.95


class TestSignFlip:
    def test_exact_all_positive(self) -> None:
        # Only the two all-same-sign patterns are as extreme: p = 2 / 2^5.
        assert stats.sign_flip_test([1, 2, 3, 4, 5]) == pytest.approx(2 / 32)

    def test_zeros_are_dropped(self) -> None:
        assert stats.sign_flip_test([0, 0, 0, 1, 2, 3, 4, 5]) == pytest.approx(2 / 32)

    def test_all_zero(self) -> None:
        assert stats.sign_flip_test([0.0, 0.0, 0.0]) == 1.0

    def test_symmetric_is_not_significant(self) -> None:
        assert stats.sign_flip_test([1, -1, 2, -2, 3, -3]) == 1.0

    def test_monte_carlo_never_zero(self, rng: np.random.Generator) -> None:
        p = stats.sign_flip_test(rng.normal(5, 1, size=60), n_resamples=1000)
        assert 0 < p <= 2 / 1001

    def test_detects_shift(self, rng: np.random.Generator) -> None:
        assert stats.sign_flip_test(rng.normal(0.5, 1, size=80)) < 0.01

    @pytest.mark.slow
    def test_type_one_error_is_controlled(self) -> None:
        rng = np.random.default_rng(1)
        sims = 400
        rejections = sum(
            stats.sign_flip_test(rng.normal(0, 1, 30), n_resamples=2000, seed=s) < 0.05
            for s in range(sims)
        )
        assert rejections / sims <= 0.075


class TestHolm:
    def test_textbook_example(self) -> None:
        assert stats.holm([0.01, 0.04, 0.03, 0.005]) == pytest.approx([0.03, 0.06, 0.06, 0.02])

    def test_monotone_and_capped(self) -> None:
        adj = stats.holm([0.9, 0.5, 0.6])
        assert max(adj) <= 1.0
        assert adj == pytest.approx([1.0, 1.0, 1.0])

    def test_empty(self) -> None:
        assert stats.holm([]) == []


class TestEffectAndPower:
    def test_cohens_dz(self) -> None:
        d = [1.0, 2.0, 3.0]
        assert stats.cohens_dz(d) == pytest.approx(2.0)
        assert stats.cohens_dz([1.0]) == 0.0
        assert stats.cohens_dz([1.0, 1.0]) == math.inf

    def test_mde_and_sample_size_are_inverse(self) -> None:
        sd, n = 0.2, 100
        mde = stats.minimum_detectable_effect(sd, n)
        assert stats.required_sample_size(sd, mde) in {n, n + 1}

    def test_mde_shrinks_with_n(self) -> None:
        assert stats.minimum_detectable_effect(0.2, 400) < stats.minimum_detectable_effect(0.2, 100)
        assert stats.minimum_detectable_effect(0.2, 1) == math.inf

    def test_sample_size_requires_positive_effect(self) -> None:
        with pytest.raises(ValueError, match="effect"):
            stats.required_sample_size(0.2, 0.0)
