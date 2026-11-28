"""NC and BNC recycling: the constants, the recycling coefficients, and the BNC estimate of Z."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

import pysmc
from pysmc.importance_sampling import normalise_weights
from pysmc.proposal.hmc import HMCProposal, UnadjustedHMCProposal
from pysmc.proposal.nuts import UnadjustedNUTSProposal
from pysmc.proposal.rw import RWProposal, UnadjustedRWProposal
from pysmc.recycling import BNCRecycling, ESSRecycling, NCRecycling
from pysmc.state import SMCState

DIM = 2
MEAN = np.array([1.0, -0.5])
SD = np.array([0.5, 1.5])
LOG_Z = 2.0  # the target is exp(LOG_Z) N(MEAN, diag(SD^2)), so its normalising constant is known


class ScaledGaussian:
    dim = DIM

    def logpdf(self, x, phi=1.0):
        return LOG_Z + multivariate_normal(MEAN, np.diag(SD**2)).logpdf(x)

    def logpdfgrad(self, x, phi=1.0):
        return -(np.asarray(x) - MEAN) / SD**2


def state_with_parents(num_particles=512, seed=0, uniform=False):
    """A state whose particles and weights are an arbitrary, imperfect fit to the target."""
    rng = np.random.default_rng(seed)
    target = ScaledGaussian()
    state = SMCState(target, num_particles)
    state.positions = rng.normal(size=(num_particles, DIM)) * 1.3 + 0.4
    state.momenta = np.zeros_like(state.positions)
    state.log_pdfs = target.logpdf(state.positions)
    state.log_pdf_grads = target.logpdfgrad(state.positions)
    log_weights = np.zeros(num_particles) if uniform else rng.normal(size=num_particles)
    state.log_weights = log_weights
    state.normalised_weights, state.log_normalising_constant = normalise_weights(log_weights)
    return state


def move(proposal, state):
    """Move the particles, then record the pre-move weights as the sampler's weight update does."""
    weights_before = state.normalised_weights.copy()
    state = proposal.propose(state)
    state.normalised_weights_old = weights_before
    return state


# --- The BNC constant --------------------------------------------------------------------------


@pytest.mark.parametrize("uniform", [False, True], ids=["weighted", "after-resampling"])
def test_bnc_constant_matches_the_formula(uniform):
    proposal = UnadjustedRWProposal(ScaledGaussian(), cov=0.5, rng=np.random.default_rng(1))
    state = move(proposal, state_with_parents(uniform=uniform))

    # log c_k = logsumexp(log pi(x_k) - log q(x_k | x_{k-1}) + log w_{k-1})
    log_q = multivariate_normal(np.zeros(DIM), 0.5 * np.eye(DIM)).logpdf(
        state.positions - state.positions_old
    )
    terms = state.target.logpdf(state.positions) - log_q + np.log(state.normalised_weights_old)
    expected = np.log(np.sum(np.exp(terms)))

    constant = BNCRecycling(proposal).calculate_constant(state).recycling_constant
    assert constant == pytest.approx(expected, rel=1e-12)


def test_bnc_constant_is_an_unbiased_estimate_of_the_normalising_constant():
    # E[pi(x_k) / q(x_k | x_{k-1})] = int pi = Z for any parent particles and weights, so the
    # average of exp(log c_k) over repeated moves from the same parents is Z. A random walk wider
    # than the target keeps pi / q bounded, so the average has low variance.
    proposal = UnadjustedRWProposal(ScaledGaussian(), cov=9.0, rng=np.random.default_rng(2))
    bnc = BNCRecycling(proposal)
    parents = state_with_parents(num_particles=256)
    ratios = np.array(
        [
            np.exp(
                bnc.calculate_constant(move(proposal, parents.copy())).recycling_constant - LOG_Z
            )
            for _ in range(400)
        ]
    )
    standard_error = ratios.std(ddof=1) / np.sqrt(len(ratios))
    assert abs(ratios.mean() - 1) < 4 * standard_error
    assert standard_error < 0.02  # the test has power to see a bias of a few percent


@pytest.mark.parametrize(
    "proposal",
    [
        RWProposal(ScaledGaussian()),
        UnadjustedHMCProposal(ScaledGaussian(), 0.2, 5),
        HMCProposal(ScaledGaussian(), 0.2, 5),
        UnadjustedNUTSProposal(ScaledGaussian(), 0.2),
    ],
    ids=["rw-accept-reject", "hmc", "hmc-accept-reject", "nuts"],
)
def test_bnc_rejects_proposals_without_a_density(proposal):
    with pytest.raises(ValueError, match="proposal density"):
        BNCRecycling(proposal)


# --- The NC constant ---------------------------------------------------------------------------


def test_nc_constant_is_the_log_normalising_constant_estimate():
    state = state_with_parents()
    state.log_weights = state.log_weights + 3.0
    expected = np.log(np.sum(np.exp(state.log_weights)))
    assert NCRecycling().calculate_constant(state).recycling_constant == pytest.approx(expected)


# --- Recycling coefficients --------------------------------------------------------------------


def test_log_constants_give_softmax_coefficients():
    constants = np.array([-2.0, 0.5, 1.0])
    expected = np.exp(constants) / np.sum(np.exp(constants))
    np.testing.assert_allclose(NCRecycling().combination_weights(constants), expected)


def test_large_log_constants_do_not_overflow():
    weights = NCRecycling().combination_weights(np.array([5000.0, 5000.0 + np.log(3.0)]))
    np.testing.assert_allclose(weights, [0.25, 0.75])


def test_linear_constants_are_proportional():
    np.testing.assert_allclose(ESSRecycling().combination_weights([1.0, 3.0]), [0.25, 0.75])


def test_non_finite_log_constants_get_no_weight():
    weights = NCRecycling().combination_weights(np.array([-np.inf, np.nan, 0.0]))
    np.testing.assert_allclose(weights, [0.0, 0.0, 1.0])


def test_no_usable_constant_falls_back_to_the_latest_estimate():
    weights = NCRecycling().combination_weights(np.array([-np.inf, -np.inf]))
    np.testing.assert_allclose(weights, [0.0, 1.0])


class _Statistics:
    def __init__(self, constants, means, variances):
        self.K, self.dim = means.shape
        self.recycling_constants = np.asarray(constants, dtype=float)
        self.mean_estimate = means
        self.variance_estimate = variances


@pytest.mark.parametrize(
    ("recycling", "constants"),
    [(NCRecycling(), np.log([1.0, 3.0])), (ESSRecycling(), [1.0, 3.0])],
    ids=["nc-log-constants", "ess-linear-constants"],
)
def test_recycled_mean_and_variance_use_the_coefficients(recycling, constants):
    means = np.array([[0.0], [2.0]])
    variances = np.array([[1.0], [4.0]])
    # coefficients 1/4 and 3/4
    stats = recycling.recycle_mean(_Statistics(constants, means, variances))
    stats = recycling.recycle_variance(stats)

    assert stats.recycled_mean_estimate[-1, 0] == pytest.approx(1.5)
    # Mixture variance: sum_i lambda_i (var_i + (mean - mean_i)^2)
    expected = 0.25 * (1.0 + 1.5**2) + 0.75 * (4.0 + 0.5**2)
    assert stats.recycled_variance_estimate[-1, 0] == pytest.approx(expected)
    # The first iteration recycles only itself
    assert stats.recycled_mean_estimate[0, 0] == pytest.approx(0.0)


# --- Recycling in the samplers -----------------------------------------------------------------


class NormalisedGaussian(ScaledGaussian):
    """N(MEAN, diag(SD^2)) with log Z = 0, so the NC/BNC log constants straddle zero."""

    def logpdf(self, x, phi=1.0):
        return super().logpdf(x, phi) - LOG_Z


@pytest.mark.parametrize("seed", range(4))
@pytest.mark.parametrize("scheme", ["nc", "bnc"])
def test_recycled_estimates_are_weighted_averages_when_log_z_is_near_zero(scheme, seed):
    # Combining log constants linearly, as c_k / sum_j c_j, divides by a sum near zero here, so
    # the "recycled" estimate is no longer an average of the per-iteration estimates. Before the
    # fix, seed 1 gave a recycled mean 7.5 away from the target mean.
    sampler = pysmc.SMCSampler(
        NormalisedGaussian(),
        proposal="rw",
        proposal_args={"cov": 0.5},
        lkernel="gaussian_approximation",
        recycling_scheme=scheme,
        seed=seed,
    )
    _, stats = sampler.run(500, 15)
    constants = stats.recycling_constants
    assert np.all(np.isfinite(constants))
    assert np.all(np.abs(constants) < 1.0)  # each estimates log Z = 0

    for k in range(stats.K):
        weights = sampler.recycling.combination_weights(constants[: k + 1])
        assert np.all(weights >= 0) and np.sum(weights) == pytest.approx(1.0)
        means = stats.mean_estimate[: k + 1]
        recycled = stats.recycled_mean_estimate[k]
        assert np.all(recycled >= means.min(axis=0) - 1e-12)
        assert np.all(recycled <= means.max(axis=0) + 1e-12)


class TemperedGaussian:
    """Prior N(0, I) and likelihood N(y; x, I), so the posterior's log Z is log N(y; 0, 2 I)."""

    dim = DIM
    y = np.array([1.0, -1.0])

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        return multivariate_normal(np.zeros(DIM)).logpdf(x) + phi * multivariate_normal(
            np.zeros(DIM)
        ).logpdf(x - self.y)

    def logpdfgrad(self, x, phi=1.0):
        x = np.asarray(x)
        return -x - phi * (x - self.y)


def test_tempered_nc_constants_estimate_the_final_normalising_constant():
    # The recorded state at each temperature is reweighted to the final target before its
    # constant is calculated, so every iteration's constant estimates the final log Z.
    log_z = multivariate_normal(np.zeros(DIM), 2 * np.eye(DIM)).logpdf(TemperedGaussian.y)
    sampler = pysmc.TemperedSMCSampler(
        TemperedGaussian(), proposal="rw", recycling_scheme="nc", seed=0
    )
    _, stats = sampler.run(2000, 10)
    np.testing.assert_allclose(stats.recycling_constants, log_z, atol=0.15)


def test_bnc_is_rejected_where_it_is_not_available():
    with pytest.raises(ValueError, match="tempered"):
        pysmc.TemperedSMCSampler(TemperedGaussian(), recycling_scheme="bnc")
    with pytest.raises(ValueError, match="proposal density"):
        pysmc.SMCSampler(TemperedGaussian(), proposal="hmc", recycling_scheme="bnc")
    with pytest.raises(ValueError, match="proposal density"):
        pysmc.AdaptiveSMCSampler(TemperedGaussian(), recycling_scheme="bnc")
