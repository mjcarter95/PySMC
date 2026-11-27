"""Pareto k-hat of importance weights, and its per-iteration record."""

import numpy as np
import pytest
from scipy.stats import genpareto

import pysmc
from pysmc.postprocessing.pareto import pareto_khat
from pysmc.target.base import TargetBase


@pytest.mark.parametrize("k", [0.2, 0.5, 0.8, 1.2])
def test_recovers_the_shape_of_a_generalised_pareto_tail(k):
    rng = np.random.default_rng(0)
    estimates = [
        pareto_khat(np.log(genpareto.rvs(k, size=20000, random_state=rng))) for _ in range(5)
    ]
    assert abs(np.mean(estimates) - k) < 0.1


def test_light_tailed_weights_have_a_small_k():
    # Weights exp(N(0, 0.1^2)) are nearly uniform
    assert pareto_khat(np.random.default_rng(1).normal(scale=0.1, size=4000)) < 0.3


def test_invariant_to_the_normalisation_and_order():
    lw = np.random.default_rng(2).normal(scale=2.0, size=1000)
    k = pareto_khat(lw)
    assert pareto_khat(lw + 123.4) == pytest.approx(k, abs=1e-12)
    assert pareto_khat(np.random.default_rng(3).permutation(lw)) == pytest.approx(k, abs=1e-12)


def test_zero_weights_are_left_out():
    lw = np.random.default_rng(4).normal(scale=2.0, size=1000)
    assert pareto_khat(np.concatenate([lw, np.full(50, -np.inf)])) == pareto_khat(lw)


def test_too_few_tail_weights_give_inf():
    assert pareto_khat(np.zeros(1)) == np.inf
    assert pareto_khat(np.random.default_rng(5).normal(size=20)) == np.inf  # tail of 4


def test_tied_largest_weights_have_no_tail():
    assert pareto_khat(np.zeros(1000)) == -np.inf
    lw = np.r_[np.random.default_rng(6).normal(size=900), np.full(100, 5.0)]
    assert pareto_khat(lw) == -np.inf


class Normal(TargetBase):
    def __init__(self, dim=2):
        self.dim = dim

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum(np.asarray(x) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -phi * np.asarray(x)


@pytest.mark.parametrize("api", ["SMCSampler", "TemperedSMCSampler", "AdaptiveSMCSampler"])
def test_recorded_per_iteration_only_when_asked(api):
    sampler = getattr(pysmc, api)(Normal(), seed=0)
    _, stats = sampler.run(128, 4, pareto_k=True)
    # Finite, or -inf for equal weights (e.g. straight after resampling in a warm-up)
    assert np.all(np.isfinite(stats.pareto_k) | (stats.pareto_k == -np.inf))
    assert np.any(np.isfinite(stats.pareto_k))
    _, stats = getattr(pysmc, api)(Normal(), seed=0).run(128, 4)
    assert np.all(np.isnan(stats.pareto_k))


def test_recording_does_not_change_the_run():
    def run(pareto_k):
        return pysmc.SMCSampler(Normal(), lkernel="gaussian_approximation", seed=3).run(
            64, 5, pareto_k=pareto_k
        )[1]

    with_k, without = run(True), run(False)
    np.testing.assert_array_equal(with_k.mean_estimate, without.mean_estimate)
    np.testing.assert_array_equal(with_k.log_normalising_constant, without.log_normalising_constant)


def test_matches_the_final_weights():
    state, stats = pysmc.SMCSampler(Normal(), lkernel="gaussian_approximation", seed=4).run(
        256, 3, pareto_k=True
    )
    assert stats.pareto_k[-1] == pareto_khat(state.log_weights)
