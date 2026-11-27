"""The adaptive sampler's warm-up on one-dimensional targets (#114)."""

import numpy as np
import pytest

import pysmc
from pysmc.target.base import TargetBase

PRIOR_VAR = 4.0
MU = 1.0
POST_VAR = 1 / (1 / PRIOR_VAR + 1)
POST_MEAN = POST_VAR * MU


class Gaussian(TargetBase):
    """N(0, 4 I) prior times a N(x; MU, I) likelihood, whose posterior is N(0.8 MU, 0.8 I)."""

    def __init__(self, dim=1):
        self.dim = dim

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        return -0.5 * np.sum(x**2, -1) / PRIOR_VAR - 0.5 * phi * np.sum((x - MU) ** 2, -1)

    def logpdfgrad(self, x, phi=1.0):
        return -np.asarray(x) / PRIOR_VAR - phi * (np.asarray(x) - MU)


@pytest.mark.parametrize("dim", [1, 3])
def test_check_epsilon_returns_a_number(dim):
    sampler = pysmc.AdaptiveSMCSampler(Gaussian(dim), seed=0)
    x = np.full(dim, 0.5)
    delta_H = sampler.adaption.step_size_adaption.CheckEpsilon(x, Gaussian(dim).logpdfgrad(x), 0.1)
    assert isinstance(delta_H, float)
    assert np.isfinite(delta_H)


@pytest.mark.parametrize("resampling_threshold", [0.5, 1.0])
def test_adaptive_sampler_on_a_1d_target(resampling_threshold):
    """The 1-D warm-up runs, also when it resamples at every iteration, and the estimates match
    the exact posterior. The tolerances are at least 3.5 standard deviations over seeds."""
    sampler = pysmc.AdaptiveSMCSampler(
        Gaussian(1), seed=0, resampling_threshold=resampling_threshold
    )
    state, stats = sampler.run(256, 10)

    assert state.positions.shape == (256, 1)
    assert np.shape(sampler.forward_kernel.step_size) == (256,)
    assert np.all(np.isfinite(sampler.forward_kernel.step_size))
    assert np.shape(stats.mean_estimate[-1]) == (1,)
    assert abs(stats.mean_estimate[-1][0] - POST_MEAN) < 0.25
    assert abs(stats.variance_estimate[-1][0] / POST_VAR - 1) < 0.35
