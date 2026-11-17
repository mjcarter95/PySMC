"""The stored log weights satisfy logsumexp(log_weights) = log Z_hat at every stage."""

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

from pysmc.adaption.parallel_windowed_adaption import StepSizeAdaption
from pysmc.importance_sampling import normalise_weights
from pysmc.initialise.gaussian import GaussianInitialiser
from pysmc.initialise.tempered import TemperedInitialiser
from pysmc.proposal.nuts import UnadjustedNUTSProposal
from pysmc.resampling.multinomial import MultinomialResampling
from pysmc.state import SMCState
from pysmc.tempered_smc_sampler import TemperedSMCSampler
from pysmc.tempering import LinearTempering

DIM = 2
LOG_C = 1.7  # log of the constant that scales the target


class ScaledStandardNormal:
    """pi(x, phi) = N(x; 0, I) * exp(phi * LOG_C), so Z(phi) = exp(phi * LOG_C)."""

    dim = DIM

    def logpdf(self, x, phi=1.0):
        return multivariate_normal(np.zeros(DIM), np.eye(DIM)).logpdf(np.asarray(x)) + phi * LOG_C

    def logpdfgrad(self, x, phi=1.0):
        return -np.asarray(x)


def test_gaussian_initialiser_reports_the_importance_sampling_estimate():
    # The initialiser proposes from N(0, I), so every weight is exactly Z = exp(LOG_C).
    state = GaussianInitialiser(ScaledStandardNormal(), None, rng=np.random.default_rng(0)).init(64)
    np.testing.assert_allclose(state.log_normalising_constant, LOG_C)
    np.testing.assert_allclose(logsumexp(state.log_weights), LOG_C)
    np.testing.assert_allclose(state.normalised_weights, 1 / 64)


def test_tempered_initialiser_reports_the_importance_sampling_estimate():
    target, num_iters = ScaledStandardNormal(), 4
    sampler = TemperedSMCSampler(target, None, tempering=LinearTempering())
    state = TemperedInitialiser(target, None, rng=np.random.default_rng(0)).init(
        64, num_iters, sampler
    )
    np.testing.assert_allclose(state.log_normalising_constant, state.phi * LOG_C)
    np.testing.assert_allclose(logsumexp(state.log_weights), state.phi * LOG_C)


def weighted_state(num_particles=64, seed=0):
    rng = np.random.default_rng(seed)
    target = ScaledStandardNormal()
    state = SMCState(target, num_particles)
    state.positions = rng.normal(size=(num_particles, DIM))
    state.momenta = rng.normal(size=(num_particles, DIM))
    state.log_pdfs = target.logpdf(state.positions)
    state.log_pdf_grads = target.logpdfgrad(state.positions)
    state.log_weights = rng.normal(size=num_particles) - 3.0
    state.normalised_weights, state.log_normalising_constant = normalise_weights(state.log_weights)
    return state


def resample_with_multinomial(state):
    return MultinomialResampling(rng=np.random.default_rng(1))._resample(state)


def resample_with_step_size_adaption(state):
    target = state.target
    proposal = UnadjustedNUTSProposal(target, multivariate_normal(np.zeros(DIM), np.eye(DIM)), 0.5)
    proposal.step_size = np.full(state.num_particles, 0.5)
    adaption = StepSizeAdaption(target, proposal, None, rng=np.random.default_rng(1))
    zeros = np.zeros(state.num_particles)
    state, _, _ = adaption.resample_epsilon(state, zeros, zeros.copy())
    return state


@pytest.mark.parametrize("resample", [resample_with_multinomial, resample_with_step_size_adaption])
def test_resampling_keeps_the_normalising_constant_estimate(resample):
    state = weighted_state()
    log_z = state.log_normalising_constant

    state = resample(state)

    assert state.log_normalising_constant == log_z
    np.testing.assert_allclose(state.normalised_weights.sum(), 1.0)
    np.testing.assert_allclose(state.log_weights, log_z - np.log(state.num_particles))
    np.testing.assert_allclose(logsumexp(state.log_weights), log_z)
