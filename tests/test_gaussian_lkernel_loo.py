"""The vectorised leave-one-out Gaussian L-kernel matches refitting without each particle."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

import pysmc
from pysmc.lkernel import GaussianApproxLKernel, GaussianApproxLOOLKernel
from pysmc.lkernel.gaussian_lkernel import add_relative_ridge
from pysmc.state import SMCState
from pysmc.target.base import TargetBase


class Normal(TargetBase):
    def __init__(self, dim=2):
        self.dim = dim

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum(np.asarray(x) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -phi * np.asarray(x)


def moved_state(dim, num_particles, seed=0, excluded=()):
    """Old and new positions one RW-like move apart, and momenta correlated with the move."""
    rng = np.random.default_rng(seed)
    state = SMCState(Normal(dim), num_particles)
    state.positions_old = rng.normal(size=(num_particles, dim))
    state.positions = state.positions_old + 0.3 * rng.normal(size=(num_particles, dim))
    state.momenta = rng.normal(size=(num_particles, dim)) + 0.5 * state.positions
    state.log_pdfs = state.target.logpdf(state.positions)
    for i in excluded:
        state.momenta[i] = np.nan
        state.log_pdfs[i] = -np.inf
    return state


def refit_reference(state, kind):
    """Refit the Gaussian to the other included particles for each particle, then condition."""
    y = state.positions_old if kind == "rw" else -state.momenta
    z = state.positions
    X = np.hstack([y, z])
    d = state.target.dim
    included = np.flatnonzero(np.all(np.isfinite(X), axis=1) & np.isfinite(state.log_pdfs))
    # The ridge is scaled by the full fit's marginal variances, the same for every particle
    marginal = np.atleast_2d(np.cov(X[included].T))[:d, :d]
    out = np.full(len(X), -np.inf)
    for i in included:
        others = X[included[included != i]]
        mean, cov = others.mean(axis=0), np.atleast_2d(np.cov(others.T))
        gain = cov[:d, d:] @ np.linalg.pinv(cov[d:, d:])
        cond_cov = add_relative_ridge(cov[:d, :d] - gain @ cov[d:, :d], marginal)
        cond_mean = mean[:d] + gain @ (z[i] - mean[d:])
        out[i] = multivariate_normal.logpdf(y[i], cond_mean, cond_cov)
    return out


@pytest.mark.parametrize("kind", ["rw", "hmc"])
@pytest.mark.parametrize(("dim", "num_particles"), [(1, 20), (2, 64), (5, 40), (10, 200)])
def test_matches_refitting_without_each_particle(kind, dim, num_particles):
    state = moved_state(dim, num_particles)
    vectorised = getattr(GaussianApproxLOOLKernel(), f"calculate_{kind}")(state)
    np.testing.assert_allclose(vectorised, refit_reference(state, kind), rtol=1e-9)


@pytest.mark.parametrize("kind", ["rw", "hmc"])
def test_excluded_particles_get_minus_inf_and_are_left_out_of_every_fit(kind):
    state = moved_state(3, 64, excluded=[0, 7, 30])
    if kind == "rw":  # the RW kernel excludes on positions and log density
        state.positions_old[[0, 7, 30]] = np.nan
    vectorised = getattr(GaussianApproxLOOLKernel(), f"calculate_{kind}")(state)
    assert np.all(vectorised[[0, 7, 30]] == -np.inf)
    np.testing.assert_allclose(vectorised, refit_reference(state, kind), rtol=1e-9)


@pytest.mark.parametrize("kind", ["rw", "hmc"])
def test_a_particle_the_others_cannot_span_is_evaluated_directly(kind):
    # Only particle 4 has a non-zero second coordinate, so without it the new positions are
    # degenerate and the rank-1 update divides by zero; the direct evaluation uses a pinv.
    state = moved_state(2, 30)
    state.positions[:, 1] = 0.0
    state.positions[4, 1] = 1.0
    vectorised = getattr(GaussianApproxLOOLKernel(), f"calculate_{kind}")(state)
    assert np.all(np.isfinite(vectorised))
    np.testing.assert_allclose(vectorised, refit_reference(state, kind), rtol=1e-9)


def test_approaches_the_gaussian_l_kernel_as_n_grows():
    # Leaving one of N particles out changes the fit by O(1/N)
    gaps = []
    for n in (100, 1000, 10000):
        state = moved_state(3, n)
        loo = GaussianApproxLOOLKernel().calculate_rw(state)
        full = GaussianApproxLKernel().calculate_rw(state)
        gaps.append(np.mean(np.abs(loo - full)))
    assert gaps[0] > 5 * gaps[1] > 25 * gaps[2]


def test_leaving_out_makes_each_density_lower_on_average():
    # A particle is less likely under a fit it didn't contribute to: the source of the
    # Gaussian L-kernel's upward bias in Z_hat.
    state = moved_state(3, 200)
    loo = GaussianApproxLOOLKernel().calculate_rw(state)
    full = GaussianApproxLKernel().calculate_rw(state)
    assert np.mean(loo) < np.mean(full)


def test_needs_at_least_three_particles():
    state = moved_state(1, 3, excluded=[0])
    with pytest.raises(ValueError, match="at least 3 particles"):
        GaussianApproxLOOLKernel().calculate_hmc(state)


def test_api_name():
    sampler = pysmc.SMCSampler(
        Normal(), proposal="hmc", lkernel="gaussian_approximation_loo", seed=0
    )
    assert isinstance(sampler.lkernel, GaussianApproxLOOLKernel)
    _, stats = sampler.run(64, 3)
    assert np.all(np.isfinite(stats.mean_estimate))
