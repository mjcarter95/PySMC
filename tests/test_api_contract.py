"""The shared interface of the top-level samplers (issue: API contract and component coupling)."""

import inspect

import numpy as np
import pytest
from scipy.special import logsumexp
from scipy.stats import multivariate_normal

import pysmc
from pysmc.api import SamplerBase, create_lkernel, create_tempering
from pysmc.executor.base import ExecutorBase
from pysmc.executor.sequential import SequentialExecutor
from pysmc.lkernel import AsymptoticLKernel
from pysmc.smc_sampler import SMCStatistics
from pysmc.state import SMCState
from pysmc.tempered_smc_sampler import TemperedSMCStatistics
from pysmc.tempering import AdaptiveTempering
from pysmc.tempering.linear_tempering import LinearTempering

DIM = 2
SAMPLERS = [pysmc.MCMCSampler, pysmc.SMCSampler, pysmc.AdaptiveSMCSampler, pysmc.TemperedSMCSampler]


class WidePrior:
    """Prior N(0, 10^2 I) and likelihood N(x; 1, I), tempered as log prior + phi log lik."""

    dim = DIM
    prior = multivariate_normal(np.zeros(DIM), 100.0 * np.eye(DIM))

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        return self.prior.logpdf(x) - 0.5 * phi * np.sum((x - 1.0) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -np.asarray(x) / 100.0 - phi * (np.asarray(x) - 1.0)


class FakeExecutor(SequentialExecutor):
    """Pretends to be one of ``num_procs`` processes, each holding identical particles.

    Like ``MPIExecutor``, ``sum`` adds its argument elementwise across the processes, so the
    caller must sum over its own particles first.
    """

    def __init__(self, num_procs):
        super().__init__()
        self.num_procs = num_procs

    def sum(self, x):
        return self.num_procs * x

    def logsumexp(self, x):
        return np.log(self.num_procs) + logsumexp(x)


def make(api, **kwargs):
    return api(WidePrior(), seed=0, **kwargs)


# --- One interface ------------------------------------------------------------------------------


@pytest.mark.parametrize("api", SAMPLERS)
def test_samplers_share_the_base_class_and_run_signature(api):
    assert issubclass(api, SamplerBase)
    assert api.run is SamplerBase.run
    assert list(inspect.signature(api.run).parameters) == [
        "self",
        "num_samples",
        "num_iters",
        "record_states",
        "verbose",
        "pareto_k",
        "distinct_particles",
        "distinct_threshold",
    ]


@pytest.mark.parametrize("api", SAMPLERS)
def test_run_returns_the_final_state_and_statistics(api):
    state, stats = make(api).run(32, 3)
    assert isinstance(state, SMCState)
    expected = TemperedSMCStatistics if api is pysmc.TemperedSMCSampler else SMCStatistics
    assert isinstance(stats, expected)
    assert stats.states is None


def test_adaptive_sampler_returns_a_state_not_a_tuple():
    # It used to return ((state, stats), stats).
    state, stats = make(pysmc.AdaptiveSMCSampler).run(32, 3)
    assert isinstance(state, SMCState)
    assert stats.total_run_time >= stats.run_time


@pytest.mark.parametrize("api", SAMPLERS)
def test_recorded_states_are_on_the_statistics(api):
    state, stats = make(api).run(32, 4, record_states=True)
    assert isinstance(state, SMCState)
    assert len(stats.states) == 4
    assert all(isinstance(s, SMCState) for s in stats.states)
    np.testing.assert_array_equal(stats.states[-1].positions, state.positions)


@pytest.mark.parametrize("api", SAMPLERS)
def test_components_are_public_attributes_shared_with_the_engine(api):
    sampler = make(api)
    assert sampler.engine.forward_kernel is sampler.forward_kernel
    assert sampler.engine.lkernel is sampler.lkernel
    assert sampler.engine.recycling is sampler.recycling
    assert sampler.engine.rng is sampler.rng
    assert sampler.initialiser.rng is sampler.rng
    assert sampler.initialiser.executor is sampler.executor
    assert not hasattr(sampler, "api")


def test_tempered_sampler_shares_its_tempering_scheme():
    sampler = make(pysmc.TemperedSMCSampler, tempering_scheme="adaptive")
    assert sampler.engine.tempering is sampler.tempering
    assert sampler.initialiser.tempering is sampler.tempering
    assert sampler.tempering.executor is sampler.executor


@pytest.mark.parametrize("api", [pysmc.MCMCSampler, pysmc.TemperedSMCSampler])
def test_accept_reject_samplers_use_the_asymptotic_lkernel(api):
    assert isinstance(make(api).lkernel, AsymptoticLKernel)


def test_asymptotic_lkernel_is_not_offered_for_unadjusted_moves():
    with pytest.raises(ValueError, match="reverse_proposal, gaussian_approximation"):
        create_lkernel("asymptotic", forward_kernel=None)


# --- Run-argument validation --------------------------------------------------------------------


@pytest.mark.parametrize("num_samples", [0, -4, 2.5, "64", True])
def test_invalid_num_samples_raises(num_samples):
    with pytest.raises(ValueError, match="num_samples must be a positive integer"):
        make(pysmc.SMCSampler).run(num_samples, 2)


@pytest.mark.parametrize("num_iters", [0, -1, 1.5, None])
def test_invalid_num_iters_raises(num_iters):
    with pytest.raises(ValueError, match="num_iters must be a positive integer"):
        make(pysmc.SMCSampler).run(16, num_iters)


def test_num_samples_must_be_a_power_of_two_under_mpi():
    sampler = pysmc.SMCSampler(WidePrior(), executor=FakeExecutor(2), seed=0)
    with pytest.raises(ValueError, match="num_samples must be a power of two"):
        sampler.run(48, 2)


def test_num_samples_must_divide_across_processes():
    # 64 particles on 3 processes used to give each 21, so only 63 existed.
    sampler = pysmc.SMCSampler(WidePrior(), executor=FakeExecutor(3), seed=0)
    with pytest.raises(ValueError, match="multiple of the number of processes"):
        sampler.run(64, 2)


def test_smc_state_raises_value_error_rather_than_asserting():
    with pytest.raises(ValueError, match="power of two"):
        SMCState(WidePrior(), 12, FakeExecutor(2))


# --- Initial distribution -----------------------------------------------------------------------


def test_default_initial_distribution_is_the_standard_normal():
    standard = multivariate_normal(np.zeros(DIM), np.eye(DIM))
    _, default = make(pysmc.SMCSampler).run(64, 3)
    _, explicit = make(pysmc.SMCSampler, initial_distribution=standard).run(64, 3)
    np.testing.assert_array_equal(default.mean_estimate, explicit.mean_estimate)
    np.testing.assert_array_equal(
        default.log_normalising_constant, explicit.log_normalising_constant
    )


def test_initial_weights_use_the_initial_distribution():
    # Drawing from the normalised target itself gives equal weights and the exact log Z.
    target = WidePrior()

    class PriorOnly(WidePrior):
        def logpdf(self, x, phi=1.0):
            return self.prior.logpdf(np.asarray(x)) + 2.0

    sampler = pysmc.SMCSampler(PriorOnly(), seed=0, initial_distribution=target.prior)
    state = sampler.initialiser.init(64)
    np.testing.assert_allclose(state.normalised_weights, 1 / 64)
    np.testing.assert_allclose(state.log_normalising_constant, 2.0)


def test_tempered_sampler_can_start_from_the_prior():
    # The first tempered target (phi = 0.1) has SD 1 / sqrt(0.01 + 0.1) = 3.02. N(0, I) draws
    # rarely reach that far, so their weighted SD falls well short; draws from the prior
    # (SD 10) cover it.
    target = WidePrior()
    true_sd = 1 / np.sqrt(0.01 + 0.1)

    def weighted_sd(state):
        w = state.normalised_weights
        return np.sqrt(w @ (state.positions - w @ state.positions) ** 2)

    default = make(pysmc.TemperedSMCSampler).initialiser.init(256, 10)
    prior = make(pysmc.TemperedSMCSampler, initial_distribution=target.prior).initialiser.init(
        256, 10
    )
    assert default.phi == prior.phi == pytest.approx(0.1)
    assert np.all(weighted_sd(default) < 0.75 * true_sd)
    np.testing.assert_allclose(weighted_sd(prior), true_sd, rtol=0.2)


def test_mcmc_chains_start_from_the_initial_distribution():
    start = multivariate_normal(np.full(DIM, 50.0), 0.01 * np.eye(DIM))
    state = make(pysmc.MCMCSampler, initial_distribution=start).initialiser.init(32)
    np.testing.assert_allclose(state.positions, 50.0, atol=1.0)
    np.testing.assert_allclose(state.normalised_weights, 1 / 32)


def test_mcmc_initial_distribution_needs_only_rvs():
    class RvsOnly:
        def rvs(self, size, random_state=None):
            return random_state.normal(size=(size, DIM))

    make(pysmc.MCMCSampler, initial_distribution=RvsOnly()).run(16, 2)
    with pytest.raises(TypeError, match="has no logpdf"):
        make(pysmc.SMCSampler, initial_distribution=RvsOnly())


def test_initial_distribution_of_the_wrong_dimension_raises():
    wrong = multivariate_normal(np.zeros(DIM + 1), np.eye(DIM + 1))
    with pytest.raises(ValueError, match="expected 16 draws of dimension 2"):
        make(pysmc.SMCSampler, initial_distribution=wrong).run(16, 2)


# --- Resampling threshold and tempering executor ------------------------------------------------


@pytest.mark.parametrize(
    "api", [pysmc.SMCSampler, pysmc.AdaptiveSMCSampler, pysmc.TemperedSMCSampler]
)
def test_resampling_threshold_reaches_the_resampler(api):
    assert make(api).engine.resample_method.resampling_threshold == 0.5
    sampler = make(api, resampling_threshold=0.25)
    assert sampler.engine.resample_method.resampling_threshold == 0.25
    with pytest.raises(ValueError, match="resampling_threshold must be in"):
        make(api, resampling_threshold=1.5)


@pytest.mark.parametrize("scheme", ["linear", "adaptive"])
def test_create_tempering_passes_the_executor(scheme):
    executor = FakeExecutor(2)
    assert create_tempering(scheme, executor).executor is executor


def test_adaptive_tempering_computes_the_ess_over_all_processes():
    # Two processes holding the same N particles must choose the same temperature as one
    # process holding both copies.
    target, rng = WidePrior(), np.random.default_rng(0)
    positions = 3.0 * rng.normal(size=(32, DIM))

    def phi_after(num_particles, executor, x):
        state = SMCState(target, num_particles, executor)
        state.positions, state.phi = x, 0.0
        return AdaptiveTempering(executor=executor).calculate_phi(state).phi

    # Before the fix, each process computed the ESS of its own 32 particles against the
    # threshold 0.5 * 64, so it could not reach it.
    split = phi_after(64, FakeExecutor(2), positions)
    together = phi_after(64, SequentialExecutor(), np.concatenate([positions, positions]))
    np.testing.assert_allclose(split, together)
    assert 0.0 < split < 1.0


def test_linear_tempering_takes_an_executor():
    executor = FakeExecutor(2)
    assert LinearTempering(executor=executor).executor is executor


def test_adaptive_tempering_takes_rank_zeros_temperature():
    class RankZeroSays(FakeExecutor):
        def bcast(self, x):
            return 0.125

    target = WidePrior()
    state = SMCState(target, 64, RankZeroSays(2))
    state.positions, state.phi = 3.0 * np.random.default_rng(0).normal(size=(32, DIM)), 0.0
    assert AdaptiveTempering(executor=state.executor).calculate_phi(state).phi == 0.125


def test_tempered_sampler_accepts_a_parallel_executor():
    # It used to reject anything but SequentialExecutor.
    class ParallelLike(ExecutorBase):
        num_procs, rank = 2, 0

    sampler = pysmc.TemperedSMCSampler(WidePrior(), executor=ParallelLike(), seed=0)
    assert sampler.engine.executor is sampler.executor
