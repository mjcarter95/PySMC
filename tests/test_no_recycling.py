"""With recycling_scheme="none", the recycled estimates are each iteration's own estimates."""

import numpy as np
import pytest

import pysmc
from pysmc.target.base import TargetBase


class TemperedGaussian(TargetBase):
    """N(0, I) prior times phi * log N(x; 1, I)."""

    def __init__(self):
        self.dim = 2

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        return -0.5 * np.sum(x**2, axis=-1) - 0.5 * phi * np.sum((x - 1.0) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        x = np.asarray(x)
        return -x - phi * (x - 1.0)


@pytest.mark.parametrize("tempered", [False, True])
@pytest.mark.parametrize("proposal", ["rw", "nuts"])
def test_no_recycling_returns_the_per_iteration_estimates(tempered, proposal):
    cls = pysmc.TemperedSMCSampler if tempered else pysmc.SMCSampler
    sampler = cls(TemperedGaussian(), proposal, recycling_scheme="none", seed=3)
    _, stats = sampler.run(64, 8)

    assert stats.recycled_mean_estimate.shape == (8, 2)
    np.testing.assert_array_equal(stats.recycled_mean_estimate, stats.mean_estimate)
    np.testing.assert_array_equal(stats.recycled_variance_estimate, stats.variance_estimate)
    # A copy, not a view of the per-iteration estimates
    assert not np.shares_memory(stats.recycled_mean_estimate, stats.mean_estimate)
