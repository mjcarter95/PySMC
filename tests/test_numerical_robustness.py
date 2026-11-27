"""Numerical robustness (#103)."""

import warnings

import numpy as np
import pytest

import pysmc
from pysmc.importance_sampling import normalise_weights
from pysmc.lkernel import GaussianApproxLKernel, GaussianApproxLOOLKernel
from pysmc.lkernel.gaussian_lkernel import RELATIVE_RIDGE, add_relative_ridge
from pysmc.state import SMCState
from pysmc.tempering import AdaptiveTempering

DIM, N = 3, 64


class StandardNormal:
    dim = DIM

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum(np.asarray(x) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -phi * np.asarray(x)


def moved_state(scale=1.0, seed=0):
    rng = np.random.default_rng(seed)
    state = SMCState(StandardNormal(), N)
    state.positions_old = scale * rng.normal(size=(N, DIM))
    state.positions = state.positions_old + scale * 0.3 * rng.normal(size=(N, DIM))
    state.momenta = rng.normal(size=(N, DIM))
    state.log_pdfs = state.target.logpdf(state.positions)
    return state


# --- 1. Relative ridge -------------------------------------------------------------------------


def test_ridge_is_relative_to_the_average_marginal_variance():
    for scale in (1e-8, 1.0, 1e8):
        marginal = scale * np.diag([1.0, 2.0, 3.0])
        conditional = 0.1 * marginal
        added = add_relative_ridge(conditional, marginal) - conditional
        np.testing.assert_allclose(added, RELATIVE_RIDGE * 2.0 * scale * np.eye(3), rtol=1e-6)


class ShiftedNormal:
    """N(m, I) with m = (-4, -2, 0, 2, 4), as in examples/smc_sampler.py: far enough from the
    N(0, I) initial particles that resampling collapses them onto very few ancestors."""

    dim = 5
    mean = np.array([-4.0, -2.0, 0.0, 2.0, 4.0])

    def logpdf(self, x, phi=1.0):
        return -0.5 * np.sum((np.asarray(x) - self.mean) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -(np.asarray(x) - self.mean)


@pytest.mark.parametrize("seed", [0, 3, 6, 15, 21])
def test_l_kernel_works_when_the_particles_share_one_ancestor(seed):
    # After resampling onto one ancestor, the new momentum is an exact function of the new
    # position, so the conditional covariance is zero up to rounding of either sign. A ridge
    # relative to that covariance was ~1e-22 and SciPy rejected the matrix at these seeds
    # (examples/smc_sampler.py in the CI examples job).
    sampler = pysmc.SMCSampler(
        ShiftedNormal(),
        proposal="hmc",
        proposal_args={"step_size": 0.2, "num_steps": 3},
        lkernel="gaussian_approximation",
        recycling_scheme="ess",
        seed=seed,
    )
    _, stats = sampler.run(32, 3)
    assert np.all(np.isfinite(stats.mean_estimate))


@pytest.mark.parametrize("scale", [1e-4, 1e3])
def test_l_kernel_is_invariant_to_the_scale_of_the_problem(scale):
    # Scaling every position by c changes each Gaussian log density by exactly -dim * log(c). A
    # fixed 1e-6 ridge breaks this when the variances are around 1e-8, as at c = 1e-4.
    lkernel = GaussianApproxLKernel()
    unscaled = lkernel.calculate_rw(moved_state(1.0))
    scaled = lkernel.calculate_rw(moved_state(scale))
    np.testing.assert_allclose(scaled, unscaled - DIM * np.log(scale), rtol=1e-6)


# --- 2. Consistent finite mask in normalise_weights --------------------------------------------


def test_non_finite_log_weights_get_zero_weight():
    log_weights = np.array([0.0, np.inf, np.nan, -np.inf, 1.0])
    weights, log_z = normalise_weights(log_weights)
    np.testing.assert_allclose(weights, [1 / (1 + np.e), 0, 0, 0, np.e / (1 + np.e)])
    np.testing.assert_allclose(log_z, np.log(1 + np.e))
    assert np.all(np.isfinite(weights))


def test_no_finite_log_weight_raises():
    with pytest.raises(ValueError, match="No particle has a finite log weight"):
        normalise_weights(np.array([-np.inf, np.nan]))


@pytest.mark.parametrize("offset", [-1e110, 1e110, -4e17, -1e15])
def test_huge_log_weights_still_sum_to_one(offset):
    """At this magnitude log N is lost to rounding in log Z, so normalising by log Z would give
    N equal log weights weight 1 each."""
    weights, _ = normalise_weights(np.full(N, offset))
    np.testing.assert_allclose(weights, 1 / N, rtol=1e-12)

    log_weights = offset + np.array([0.0, 1e100, -np.inf, 1e100]) * (offset < -1e100)
    weights, _ = normalise_weights(log_weights)
    assert np.isclose(np.sum(weights), 1.0) and weights[2] == 0.0


def test_ordinary_log_weights_are_normalised_by_log_z():
    """The usual path is unchanged: exp(log_weights - log Z), to the last bit."""
    log_weights = np.random.default_rng(0).normal(scale=30.0, size=N) - 500.0
    weights, log_z = normalise_weights(log_weights)
    np.testing.assert_array_equal(weights, np.exp(log_weights - log_z))


def test_resampling_after_huge_log_weights():
    """SMC with HMC on a very narrow Gaussian: divergent moves give log weights of about -4e110,
    equal after resampling, which used to give weights summing to N and crash resampling."""

    class Narrow:
        dim = 2

        def logpdf(self, x, phi=1.0):
            return -0.5 * np.sum((np.asarray(x) / 0.01) ** 2, -1)

        def logpdfgrad(self, x, phi=1.0):
            return -np.asarray(x) / 1e-4

    sampler = pysmc.SMCSampler(
        Narrow(), proposal="hmc", proposal_args={"step_size": 0.05, "num_steps": 20}, seed=0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # the target's own overflow
        state, stats = sampler.run(64, 5)
    assert np.isclose(np.sum(state.normalised_weights), 1.0)
    assert stats.resampled.any()


# --- 3. Leave-one-out L-kernel scale equivariance --------------------------------------------


@pytest.mark.parametrize("scale", [1e-4, 1e4])
def test_loo_l_kernel_is_finite_and_scale_equivariant(scale):
    # The leave-one-out covariance is a rank-1 downdate of a ridged, Cholesky-factored fit, so
    # it stays positive definite and the density shifts by -dim log(scale) like the Gaussian's.
    lkernel = GaussianApproxLOOLKernel()
    unscaled = lkernel.calculate_rw(moved_state(1.0))
    scaled = lkernel.calculate_rw(moved_state(scale))
    assert np.all(np.isfinite(unscaled))
    np.testing.assert_allclose(scaled, unscaled - DIM * np.log(scale), rtol=1e-6)


# --- 4. Adaptive tempering's linearity check -----------------------------------------------------


class Tempered:
    """N(0, 4 I) prior times an N(1, I) likelihood, in one of three forms."""

    dim = DIM

    def __init__(self, form):
        self.form = form

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        log_prior = -0.125 * np.sum(x**2, axis=-1)
        log_lik = -0.5 * np.sum((x - 1.0) ** 2, axis=-1)
        if self.form == "linear":
            return log_prior + phi * log_lik
        if self.form == "nonlinear":  # tempering inside a mixture, as the multimodal examples do
            return log_prior + np.logaddexp(
                np.log(0.5) + phi * log_lik, np.log(0.5) + phi * 0.5 * log_lik
            )
        return log_prior + log_lik  # "constant": ignores phi

    def logpdfgrad(self, x, phi=1.0):
        return np.zeros_like(np.asarray(x))


def initial_tempering_step(form):
    state = SMCState(Tempered(form), N)
    state.positions = 2.0 * np.random.default_rng(0).normal(size=(N, DIM))
    state.phi = 0.0
    tempering = AdaptiveTempering()
    tempering.calculate_phi(state)
    tempering.calculate_phi(state)  # the check runs only on the first call
    return state


def test_linear_target_does_not_warn():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        initial_tempering_step("linear")


def test_non_linear_target_warns_once():
    with pytest.warns(UserWarning, match="isn't linear in phi") as record:
        initial_tempering_step("nonlinear")
    assert len([w for w in record if "linear in phi" in str(w.message)]) == 1


def test_target_that_ignores_phi_warns():
    with pytest.warns(UserWarning, match="doesn't change with phi"):
        state = initial_tempering_step("constant")
    assert state.phi == 1.0


# --- 6. Gaussian L-kernel with particles that can't be evaluated ---------------------------------


def test_non_finite_particles_are_left_out_of_the_l_kernel_fit():
    state = moved_state()
    state.momenta[[3, 10, 40]] = [np.nan, np.inf, -np.inf]
    values = GaussianApproxLKernel().calculate_hmc(state)

    finite = np.ones(N, dtype=bool)
    finite[[3, 10, 40]] = False
    assert np.all(values[~finite] == -np.inf)

    # The finite particles get the L-kernel fitted to the finite particles alone.
    subset = SMCState(StandardNormal(), int(finite.sum()))
    subset.positions, subset.momenta = state.positions[finite], state.momenta[finite]
    subset.log_pdfs = state.log_pdfs[finite]
    expected = GaussianApproxLKernel().calculate_hmc(subset)
    np.testing.assert_allclose(values[finite], expected, rtol=1e-10)


def test_l_kernel_needs_two_finite_particles():
    state = moved_state()
    state.momenta[1:] = np.nan
    with pytest.raises(ValueError, match="at least 2 particles whose move could be evaluated"):
        GaussianApproxLKernel().calculate_hmc(state)


def test_particles_with_minus_inf_log_density_are_left_out_of_the_fit():
    # A diverged trajectory can leave finite but huge values (1e208 on Stan's arma), which
    # overflow the covariance; its log density is -inf, so that is what excludes it.
    state = moved_state()
    state.momenta[[5, 6]] = 1e208
    state.log_pdfs[[5, 6]] = -np.inf
    values = GaussianApproxLKernel().calculate_hmc(state)
    assert np.all(values[[5, 6]] == -np.inf)
    assert np.all(np.isfinite(np.delete(values, [5, 6])))


def test_overflowing_covariance_raises_a_clear_error():
    state = moved_state()
    state.momenta[5], state.momenta[6] = 1e208, -1e208  # finite log density: kept in the fit
    with pytest.raises(ValueError, match="covariance overflowed"):
        GaussianApproxLKernel().calculate_hmc(state)


class Walled(StandardNormal):
    """N(0, I) inside |x_i| < 2.5; outside, the target can't be evaluated, as for a Stan model
    out of its support (StanModel returns -inf for the log density and its gradient)."""

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        inside = np.all(np.abs(x) < 2.5, axis=-1)
        return np.where(inside, super().logpdf(x, phi), -np.inf)

    def logpdfgrad(self, x, phi=1.0):
        x = np.asarray(x)
        inside = np.all(np.abs(x) < 2.5, axis=-1, keepdims=True)
        return np.where(inside, super().logpdfgrad(x, phi), -np.inf)


def test_hmc_with_gaussian_l_kernel_survives_divergent_trajectories():
    # Some HMC trajectories leave the support and come back with non-finite momenta. The fit
    # used to include them, so the whole covariance became NaN and the run failed.
    sampler = pysmc.SMCSampler(
        Walled(),
        proposal="hmc",
        proposal_args={"step_size": 0.9, "num_steps": 5},
        lkernel="gaussian_approximation",
        seed=0,
    )
    _, stats = sampler.run(N, 5, record_states=True)
    assert any(not np.all(np.isfinite(s.momenta)) for s in stats.states)  # some did diverge
    assert np.all(np.isfinite(stats.mean_estimate))
    assert np.all(np.isfinite(stats.variance_estimate))


# --- Tempered runs that end before phi = 1 -------------------------------------------------------


class Regression:
    """Prior N(0, 10^2 I) and a sharp likelihood, so adaptive tempering needs many steps."""

    dim = DIM

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        log_prior = -0.5 * np.sum(x**2, axis=-1) / 100.0
        log_lik = -0.5 * np.sum((x - 1.0) ** 2, axis=-1) / 0.01**2
        return log_prior + phi * log_lik


def test_tempered_run_that_ends_below_phi_one_warns():
    sampler = pysmc.TemperedSMCSampler(Regression(), tempering_scheme="adaptive", seed=0)
    with pytest.warns(UserWarning, match="before reaching the target"):
        _, stats = sampler.run(N, 2)
    assert stats.phi[-1] < 1.0


def test_tempered_run_that_reaches_phi_one_does_not_warn():
    sampler = pysmc.TemperedSMCSampler(StandardNormal(), tempering_scheme="linear", seed=0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        _, stats = sampler.run(N, 3)
    assert stats.phi[-1] == 1.0
