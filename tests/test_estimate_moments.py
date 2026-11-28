"""Importance-sampling estimates of the moments at one iteration and recycled tempered run."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from pysmc.executor.sequential import SequentialExecutor
from pysmc.importance_sampling import (
    estimate_moments,
    estimate_moments_tempered,
    normalise_weights,
)
from pysmc.recycling.ess import ESSRecycling
from pysmc.resampling.systematic import SystematicResampling
from pysmc.state import SMCState
from pysmc.tempered_smc_sampler import TemperedSMCStatistics

DIM = 2
MEAN = np.array([1.5, -2.0])
REF_SD = 3.0


class GeometricBridge:
    """pi(x, phi) ∝ N(x; 0, REF_SD^2 I)^(1 - phi) N(x; MEAN, I)^phi, so pi(x, 1) = N(MEAN, I)."""

    dim = DIM

    def __init__(self):
        self.reference = multivariate_normal(np.zeros(DIM), REF_SD**2 * np.eye(DIM))
        self.posterior = multivariate_normal(MEAN, np.eye(DIM))

    def logpdf(self, x, phi=1.0):
        return (1 - phi) * self.reference.logpdf(x) + phi * self.posterior.logpdf(x)


def _weighted_state(target, phi, num_particles, rng):
    """State whose weighted particles target pi(., phi), drawn from a wide importance proposal."""
    proposal = multivariate_normal(np.zeros(DIM), 4.0**2 * np.eye(DIM))
    state = SMCState(target, num_particles)
    state.phi = phi
    state.positions = proposal.rvs(size=num_particles, random_state=rng)
    state.momenta = np.zeros_like(state.positions)
    state.log_weights = target.logpdf(state.positions, phi=phi) - proposal.logpdf(state.positions)
    state.normalised_weights, _ = normalise_weights(state.log_weights)
    return state


def test_estimates_are_the_weighted_mean_and_variance():
    rng = np.random.default_rng(0)
    state = _weighted_state(GeometricBridge(), 1.0, 64, rng)
    state.normalised_weights[::9] = 0.0
    state.positions[::9] = np.inf  # zero-weight particles don't contribute, even when non-finite
    state.normalised_weights /= state.normalised_weights.sum()
    mean, variance = estimate_moments(state)
    keep = state.normalised_weights > 0
    x, w = state.positions[keep], state.normalised_weights[keep]
    expected_mean = np.average(x, axis=0, weights=w)
    np.testing.assert_allclose(mean, expected_mean, rtol=1e-12)
    np.testing.assert_allclose(
        variance, np.average((x - expected_mean) ** 2, axis=0, weights=w), rtol=1e-12
    )


def test_tempered_estimates_target_final_distribution():
    rng = np.random.default_rng(0)
    target = GeometricBridge()
    phis = [0.25, 0.5, 0.75, 1.0]
    num_particles = 20_000
    states = [_weighted_state(target, phi, num_particles, rng) for phi in phis]
    stats = TemperedSMCStatistics(num_particles, len(phis), DIM, SequentialExecutor())

    _, stats = estimate_moments_tempered(
        states,
        stats,
        recycling=ESSRecycling(),
        resampler=SystematicResampling(rng=np.random.default_rng(1)),
    )

    # Every iteration's estimator and the recycled estimate target pi = N(MEAN, I).
    np.testing.assert_allclose(stats.mean_estimate, np.tile(MEAN, (len(phis), 1)), atol=0.1)
    np.testing.assert_allclose(stats.variance_estimate, np.ones((len(phis), DIM)), atol=0.15)
    np.testing.assert_allclose(stats.recycled_mean_estimate[-1], MEAN, atol=0.05)
    np.testing.assert_allclose(stats.recycled_variance_estimate[-1], np.ones(DIM), atol=0.1)

    # Recycling constants are ESSs of the pi / pi_t weights, so iterations closer to pi get more
    # weight and the final iteration (pi_t = pi) has uniform weights, i.e. ESS = N.
    assert np.all(np.diff(stats.recycling_constants) > 0)
    assert stats.recycling_constants[-1] == pytest.approx(num_particles)


def test_tempered_estimates_do_not_modify_recorded_states():
    rng = np.random.default_rng(2)
    target = GeometricBridge()
    states = [_weighted_state(target, phi, 500, rng) for phi in (0.5, 1.0)]
    positions = [s.positions.copy() for s in states]
    weights = [s.normalised_weights.copy() for s in states]
    stats = TemperedSMCStatistics(500, 2, DIM, SequentialExecutor())

    estimate_moments_tempered(states, stats, resampler=SystematicResampling(rng=rng))

    for state, x, w in zip(states, positions, weights, strict=True):
        np.testing.assert_array_equal(state.positions, x)
        np.testing.assert_array_equal(state.normalised_weights, w)
