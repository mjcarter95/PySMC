"""The Gaussian-mixture L-kernel: the vectorised conditional density, its fit and the API."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

import pysmc
from pysmc.lkernel import GaussianApproxLKernel, GaussianMixtureApproxLKernel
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


def moved_state(dim, num_particles, seed=0, excluded=(), centres=None):
    """Particles one RW-like move apart, optionally in clusters around ``centres``."""
    rng = np.random.default_rng(seed)
    state = SMCState(Normal(dim), num_particles)
    state.positions_old = rng.normal(size=(num_particles, dim))
    if centres is not None:
        state.positions_old += np.asarray(centres)[rng.integers(len(centres), size=num_particles)]
    state.positions = state.positions_old + 0.3 * rng.normal(size=(num_particles, dim))
    state.momenta = rng.normal(size=(num_particles, dim)) + 0.5 * state.positions
    state.log_pdfs = state.target.logpdf(state.positions)
    for i in excluded:
        state.momenta[i] = np.nan
        state.log_pdfs[i] = -np.inf
    return state


def loop_reference(lkernel, state, kind, seed):
    """p(y | z) of the fitted mixture, one particle and one component at a time, with SciPy."""
    y = state.positions_old if kind == "rw" else -state.momenta
    z = state.positions
    d = state.target.dim
    lkernel.rng = np.random.default_rng(seed)
    finite, mixture = lkernel._fit(state, np.hstack([y, z]))
    out = np.full(len(y), -np.inf)
    for i in np.flatnonzero(finite):
        numerator = denominator = 0.0
        for c in range(lkernel.n_components):
            mean, cov = mixture.means_[c], mixture.covariances_[c]
            gain = cov[:d, d:] @ np.linalg.pinv(cov[d:, d:])
            cond_cov = add_relative_ridge(cov[:d, :d] - gain @ cov[d:, :d], cov[:d, :d])
            p_z = mixture.weights_[c] * multivariate_normal.pdf(z[i], mean[d:], cov[d:, d:])
            numerator += p_z * multivariate_normal.pdf(
                y[i], mean[:d] + gain @ (z[i] - mean[d:]), cond_cov
            )
            denominator += p_z
        out[i] = np.log(numerator / denominator)
    return out


@pytest.mark.parametrize("kind", ["rw", "hmc"])
@pytest.mark.parametrize(("dim", "n_components"), [(1, 2), (3, 3)])
def test_vectorised_matches_the_loop(kind, dim, n_components):
    state = moved_state(dim, 200, excluded=[5])
    lkernel = GaussianMixtureApproxLKernel(n_components, rng=np.random.default_rng(1))
    vectorised = getattr(lkernel, f"calculate_{kind}")(state)
    reference = loop_reference(lkernel, state, kind, seed=1)
    assert vectorised[5] == -np.inf
    np.testing.assert_allclose(vectorised, reference, rtol=1e-10)


@pytest.mark.parametrize("kind", ["rw", "hmc"])
def test_one_component_is_the_gaussian_l_kernel_up_to_o_1_over_n(kind):
    # EM's maximum-likelihood covariance divides by N, the Gaussian L-kernel's by N - 1
    state = moved_state(3, 5000)
    mixture = getattr(
        GaussianMixtureApproxLKernel(1, rng=np.random.default_rng(0)), f"calculate_{kind}"
    )
    gaussian = getattr(GaussianApproxLKernel(), f"calculate_{kind}")
    np.testing.assert_allclose(mixture(state), gaussian(state), atol=5e-3)


def test_fits_a_bimodal_move_better_than_one_gaussian():
    # Two clusters whose moves differ: the mixture's conditional should be a closer fit to the
    # optimal L-kernel, so the particles' own L-kernel densities are higher on average.
    rng = np.random.default_rng(3)
    state = moved_state(2, 2000, centres=[[-6.0, 0.0], [6.0, 0.0]])
    left = state.positions_old[:, 0] < 0
    state.positions[left] = state.positions_old[left] + 0.05 * rng.normal(size=(left.sum(), 2))
    mixture = GaussianMixtureApproxLKernel(2, rng=np.random.default_rng(0)).calculate_rw(state)
    gaussian = GaussianApproxLKernel().calculate_rw(state)
    assert np.mean(mixture) > np.mean(gaussian) + 1.0


def test_the_same_seed_gives_the_same_fit_and_the_rng_advances():
    state = moved_state(2, 300)
    first = GaussianMixtureApproxLKernel(3, rng=np.random.default_rng(7)).calculate_rw(state)
    second = GaussianMixtureApproxLKernel(3, rng=np.random.default_rng(7)).calculate_rw(state)
    np.testing.assert_array_equal(first, second)
    rng = np.random.default_rng(7)
    GaussianMixtureApproxLKernel(3, rng=rng).calculate_rw(state)
    assert rng.integers(2**31 - 1) != np.random.default_rng(7).integers(2**31 - 1)


def test_needs_two_particles_per_component():
    with pytest.raises(ValueError, match="at least 6 particles"):
        GaussianMixtureApproxLKernel(3).calculate_rw(moved_state(1, 5))
    with pytest.raises(ValueError, match="n_components"):
        GaussianMixtureApproxLKernel(0)


def test_api_name_seeds_the_fit_from_the_sampler():
    def run(seed):
        sampler = pysmc.SMCSampler(Normal(), lkernel="gaussian_mixture", seed=seed)
        assert isinstance(sampler.lkernel, GaussianMixtureApproxLKernel)
        assert sampler.lkernel.rng is sampler.rng
        return sampler.run(64, 3)[1].mean_estimate

    np.testing.assert_array_equal(run(0), run(0))
    assert np.all(np.isfinite(run(0)))
