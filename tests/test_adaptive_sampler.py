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


@pytest.mark.parametrize("dim", [1, 3])
def test_adaptive_sampler_with_hmc(dim):
    """The warm-up tunes unadjusted HMC, and the estimates match the exact posterior.

    Unadjusted HMC's weights vary more than NUTS's, so the test averages the estimates over the
    sampling iterations. The tolerances are at least 3.5 standard deviations over 40 seeds.
    """
    sampler = pysmc.AdaptiveSMCSampler(
        Gaussian(dim), seed=0, proposal="hmc", proposal_args={"num_steps": 5}
    )
    assert isinstance(sampler.forward_kernel, pysmc.proposal.UnadjustedHMCProposal)
    state, stats = sampler.run(256, 10)

    step_size = np.asarray(sampler.forward_kernel.step_size)
    assert step_size.shape == (256,)
    assert np.all(np.isfinite(step_size)) and np.all(step_size > 0)
    assert sampler.forward_kernel.num_steps == 5
    K = stats.adaption_K
    assert np.all(np.abs(np.mean(stats.mean_estimate[K:], 0) - POST_MEAN) < 0.4)
    assert np.all(np.abs(np.mean(stats.variance_estimate[K:], 0) / POST_VAR - 1) < 0.45)


def test_hmc_step_size_tracks_acceptance_statistic():
    """Unadjusted HMC takes every move, so its acceptance rate is 1. The warm-up adapts on the
    acceptance statistic instead, so the tuned step size is not driven to the largest value."""
    target = Gaussian(3)
    sampler = pysmc.AdaptiveSMCSampler(target, seed=1, proposal="hmc")
    state, _ = sampler.run(256, 5)
    hmc = sampler.forward_kernel
    # One more move at the tuned step size: the mean acceptance statistic is near the 0.8 target
    hmc.propose(state)
    assert 0.6 < np.mean(hmc.acceptance_statistic()) < 0.97


def test_acceptance_statistic_of_hmc_and_nuts():
    target = Gaussian(2)
    state = pysmc.AdaptiveSMCSampler(target, seed=2).initialiser.init(64, 1)

    hmc = pysmc.proposal.UnadjustedHMCProposal(target, 0.3, 4, rng=np.random.default_rng(0))
    with pytest.raises(RuntimeError, match="propose first"):
        hmc.acceptance_statistic()
    hmc.propose(state.copy())
    expected = np.minimum(1.0, np.exp(hmc.last_log_acceptance_ratio))
    np.testing.assert_array_equal(hmc.acceptance_statistic(), expected)
    assert np.all(hmc.last_acceptance_probability == 1.0)  # unadjusted: every move taken

    nuts = pysmc.proposal.UnadjustedNUTSProposal(target, 0.3, rng=np.random.default_rng(0))
    nuts.propose(state.copy())
    np.testing.assert_array_equal(nuts.acceptance_statistic(), nuts.last_acceptance_probability)


def test_divergent_hmc_move_scores_zero():
    hmc = pysmc.proposal.UnadjustedHMCProposal(Gaussian(1), 0.3, 4)
    hmc.last_log_acceptance_ratio = np.array([np.nan, -np.inf, 0.5, -1.0])
    np.testing.assert_allclose(hmc.acceptance_statistic(), [0.0, 0.0, 1.0, np.exp(-1.0)])


def test_adaptive_sampler_rejects_other_proposals():
    with pytest.raises(ValueError, match="Invalid proposal 'rw'"):
        pysmc.AdaptiveSMCSampler(Gaussian(1), proposal="rw")


def test_mu_factor_defaults_by_proposal():
    assert pysmc.AdaptiveSMCSampler(Gaussian(1), proposal="nuts").adaption.mu_factor == 10.0
    assert pysmc.AdaptiveSMCSampler(Gaussian(1), proposal="hmc").adaption.mu_factor == 1.0
    sampler = pysmc.AdaptiveSMCSampler(
        Gaussian(1), adaptation_args={"mu_factor": 2.0, "target_acceptance": 0.65}
    )
    assert sampler.adaption.mu_factor == 2.0
    assert sampler.adaption.step_size_adaption.delta == 0.65
    with pytest.raises(ValueError, match="mu_factor"):
        pysmc.AdaptiveSMCSampler(Gaussian(1), adaptation_args={"mu_factor": 0.0})
    with pytest.raises(ValueError, match="target_acceptance"):
        pysmc.AdaptiveSMCSampler(Gaussian(1), adaptation_args={"target_acceptance": 1.0})


def test_first_dual_averaging_update_is_not_exp_mu():
    """The first update is Stan's iteration m = 1, so it moves away from exp(mu)."""
    sampler = pysmc.AdaptiveSMCSampler(Gaussian(1), proposal="hmc")
    adaption = sampler.adaption.step_size_adaption
    mu = np.log(np.array([1.0, 1.0]))
    adaption.adapt(np.array([0.0, 1.0]), np.zeros(2), mu, 0)
    step = np.asarray(sampler.forward_kernel.step_size)
    assert step[0] < 1.0 < step[1]  # low acceptance shrinks the step, high acceptance grows it


@pytest.mark.parametrize("metric_adaptation", ["window", "iteration", "welford"])
def test_metric_adaptation_modes(metric_adaptation):
    sampler = pysmc.AdaptiveSMCSampler(
        Gaussian(3), seed=0, adaptation_args={"metric_adaptation": metric_adaptation}
    )
    state, stats = sampler.run(256, 10)
    inv_metric = sampler.forward_kernel.inv_metric
    assert np.all(np.isfinite(inv_metric)) and np.all(inv_metric > 0)
    # The posterior variance is 0.8 in every dimension
    assert np.all(np.abs(inv_metric / POST_VAR - 1) < 0.5)
    assert np.all(np.abs(stats.mean_estimate[-1] - POST_MEAN) < 0.25)


def test_iteration_metric_survives_a_collapsed_cloud():
    """A cloud collapsed onto one point (ESS 1, variance 0) keeps most of the current metric."""
    from pysmc.adaption.fixed_target import IterationMetricAdaptation

    sampler = pysmc.AdaptiveSMCSampler(Gaussian(2), seed=0)
    kernel = sampler.forward_kernel
    kernel.set_metric(np.array([2.0, 3.0]))
    state = sampler.initialiser.init(16, 1)
    state.positions = np.zeros((16, 2))
    state.normalised_weights = np.r_[1.0, np.zeros(15)]
    metric = IterationMetricAdaptation(kernel, accumulate=False)
    metric.adapt(state)
    np.testing.assert_allclose(kernel.inv_metric, np.array([2.0, 3.0]) * 5 / 6)


def test_welford_pools_iterations_by_ess():
    """Two clouds with equal ESS pool to the variance of their union."""
    from pysmc.adaption.fixed_target import IterationMetricAdaptation

    sampler = pysmc.AdaptiveSMCSampler(Gaussian(1), seed=0)
    kernel = sampler.forward_kernel
    metric = IterationMetricAdaptation(kernel, accumulate=True, shrinkage=0.0)
    state = sampler.initialiser.init(4, 1)
    state.normalised_weights = np.full(4, 0.25)
    a, b = np.array([[0.0], [1.0], [2.0], [3.0]]), np.array([[10.0], [11.0], [12.0], [13.0]])
    state.positions = a
    metric.adapt(state)
    state.positions = b
    metric.adapt(state)
    np.testing.assert_allclose(kernel.inv_metric, np.var(np.r_[a, b]))


def test_invalid_metric_adaptation():
    with pytest.raises(ValueError, match="metric_adaptation"):
        pysmc.AdaptiveSMCSampler(Gaussian(1), adaptation_args={"metric_adaptation": "x"})


def test_metric_adaptation_defaults_to_iteration():
    sampler = pysmc.AdaptiveSMCSampler(Gaussian(1))
    assert sampler.adaption.metric_adaptation == "iteration"
    assert sampler.adaption.iteration_metric is not None
    assert not sampler.adaption.iteration_metric.accumulate


def test_iteration_metric_ignores_diverged_particles():
    """A diverged particle (infinite position, weight 0) doesn't make the metric NaN."""
    from pysmc.adaption.fixed_target import IterationMetricAdaptation

    sampler = pysmc.AdaptiveSMCSampler(Gaussian(1), seed=0)
    kernel = sampler.forward_kernel
    metric = IterationMetricAdaptation(kernel, accumulate=False, shrinkage=0.0)
    state = sampler.initialiser.init(4, 1)
    state.positions = np.array([[0.0], [2.0], [np.inf], [np.nan]])
    state.normalised_weights = np.array([0.5, 0.5, 0.0, 0.0])
    metric.adapt(state)
    np.testing.assert_allclose(kernel.inv_metric, [1.0])
