"""Tempered CESS recycling: each iteration's resampled particles are reweighted to the target
from uniform weights, so the CESS constant equals the ESS one (and never exceeds N)."""

import numpy as np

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


def run(scheme):
    sampler = pysmc.TemperedSMCSampler(TemperedGaussian(), "rw", recycling_scheme=scheme, seed=4)
    return sampler.run(64, 10)[1]


def test_tempered_cess_constants_equal_ess():
    cess, ess = run("cess"), run("ess")
    assert np.all(cess.recycling_constants <= 64 * (1 + 1e-12))
    np.testing.assert_allclose(cess.recycling_constants, ess.recycling_constants, rtol=1e-10)
    np.testing.assert_allclose(cess.recycled_mean_estimate, ess.recycled_mean_estimate)
