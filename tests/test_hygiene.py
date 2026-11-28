"""Engineering hygiene (#104)."""

import numpy as np
import pytest

import pysmc
from pysmc.executor.sequential import SequentialExecutor
from pysmc.proposal.utils import DiagonalGaussian, draw_rows
from pysmc.random import ParticleRandom, Site
from pysmc.smc_sampler import SMCStatistics
from pysmc.state import SMCState


class Normal:
    def __init__(self, dim):
        self.dim = dim

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum(np.asarray(x) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -phi * np.asarray(x)


# --- 1. Preallocated statistics ----------------------------------------------------------------


def state_with(value, dim=2, num_particles=4):
    """A state whose moments, ESS and log Z are all determined by ``value``."""
    state = SMCState(Normal(dim), num_particles)
    state.positions = np.full((num_particles, dim), float(value))
    state.normalised_weights = np.full(num_particles, 1 / num_particles)
    state.log_normalising_constant = -float(value)
    state.recycling_constant = 2.0 * value
    state.acceptance_rate = np.full(num_particles, 0.5)
    state.resampled = value % 2 == 0
    return state


def test_statistics_grow_past_their_initial_capacity():
    stats = SMCStatistics(4, 2, SequentialExecutor(), capacity=2)
    for k in range(11):
        stats.update(state_with(k))
    assert stats.K == 11
    assert stats.mean_estimate.shape == (11, 2) and stats.ess.shape == (11,)
    np.testing.assert_array_equal(stats.mean_estimate[:, 0], np.arange(11))
    np.testing.assert_array_equal(stats.log_normalising_constant, -np.arange(11))
    np.testing.assert_array_equal(stats.recycling_constants, 2.0 * np.arange(11))
    np.testing.assert_array_equal(stats.acceptance_rate, 0.5)
    np.testing.assert_array_equal(stats.resampled, np.arange(11) % 2 == 0)
    assert stats.resampled.dtype == bool
    # Doubling: 2 -> 4 -> 8 -> 16, not one reallocation per iteration.
    assert len(stats._buffers["ess"]) == 16


def test_statistics_attributes_can_be_assigned():
    stats = SMCStatistics(4, 2, SequentialExecutor())
    stats.K = 3
    stats.mean_estimate = np.ones((3, 2))
    np.testing.assert_array_equal(stats.mean_estimate, np.ones((3, 2)))


def test_long_run_records_every_iteration():
    _, stats = pysmc.SMCSampler(Normal(2), seed=0).run(16, 100)
    assert stats.K == 100
    assert stats.mean_estimate.shape == (100, 2)
    assert np.all(np.isfinite(stats.log_normalising_constant))


# --- 2. One (num, dim) shape for every proposal's draws ----------------------------------------


@pytest.mark.parametrize(("num", "dim"), [(5, 1), (1, 3), (1, 1), (4, 3)])
def test_draw_rows_always_returns_one_row_per_sample(num, dim):
    dist = DiagonalGaussian(np.full(dim, 2.0))
    draws = draw_rows(dist, ParticleRandom(0).draws(np.arange(num)), Site.MOMENTUM, dim)
    assert draws.shape == (num, dim)


@pytest.mark.parametrize("proposal", ["rw", "hmc", "nuts"])
def test_one_dimensional_targets_run(proposal):
    state, stats = pysmc.SMCSampler(Normal(1), proposal=proposal, seed=0).run(16, 3)
    assert state.positions.shape == (16, 1)
    assert np.all(np.isfinite(stats.mean_estimate))


# --- 4. Scalar log normalising constant ---------------------------------------------------------


def test_log_normalising_constant_starts_as_a_scalar():
    state = SMCState(Normal(2), 8)
    assert np.ndim(state.log_normalising_constant) == 0
    assert state.log_normalising_constant == 0.0


# --- 5. The warm-up progress bar respects verbose ----------------------------------------------


def test_warm_up_progress_bar_is_shown_only_when_verbose(capsys):
    pysmc.AdaptiveSMCSampler(Normal(2), seed=0).run(16, 2, verbose=False)
    assert "Warmup" not in capsys.readouterr().err
    pysmc.AdaptiveSMCSampler(Normal(2), seed=0).run(16, 2, verbose=True)
    err = capsys.readouterr().err
    assert "Warmup Phase 5" in err and "Sampling" in err


# --- Targets without a gradient work with the random walk ----------------------------------------


class LogpdfOnly:
    """A target with no logpdfgrad."""

    dim = 2

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum(np.asarray(x) ** 2, axis=-1)


RANDOM_WALK_SAMPLERS = {
    "smc": lambda t: pysmc.SMCSampler(t, seed=0),
    "smc-gaussian-lkernel-bnc": lambda t: pysmc.SMCSampler(
        t, lkernel="gaussian_approximation", recycling_scheme="bnc", seed=0
    ),
    "mcmc": lambda t: pysmc.MCMCSampler(t, seed=0),
    "tempered-linear": lambda t: pysmc.TemperedSMCSampler(t, seed=0),
    "tempered-adaptive": lambda t: pysmc.TemperedSMCSampler(
        t, tempering_scheme="adaptive", recycling_scheme="nc", seed=0
    ),
}


@pytest.mark.parametrize("name", RANDOM_WALK_SAMPLERS)
def test_random_walk_samplers_run_without_logpdfgrad(name):
    state, stats = RANDOM_WALK_SAMPLERS[name](LogpdfOnly()).run(32, 3)
    assert np.all(np.isfinite(stats.mean_estimate))
    assert not state.gradients and np.all(np.isnan(state.log_pdf_grads))


@pytest.mark.parametrize("name", RANDOM_WALK_SAMPLERS)
def test_random_walk_never_evaluates_the_gradient(name):
    # Gradients were computed after every move and thrown away; on a Stan model that doubled
    # the cost of each RW iteration.
    class CountingNormal(Normal):
        calls = 0

        def logpdfgrad(self, x, phi=1.0):
            CountingNormal.calls += 1
            return super().logpdfgrad(x, phi)

    RANDOM_WALK_SAMPLERS[name](CountingNormal(2)).run(32, 3)
    assert CountingNormal.calls == 0


@pytest.mark.parametrize("proposal", ["hmc", "nuts"])
def test_gradient_proposals_need_logpdfgrad(proposal):
    with pytest.raises(TypeError, match="needs the gradient of the target's log density"):
        pysmc.SMCSampler(LogpdfOnly(), proposal=proposal)
    with pytest.raises(TypeError, match="UnadjustedNUTSProposal needs the gradient"):
        pysmc.AdaptiveSMCSampler(LogpdfOnly())


@pytest.mark.parametrize("proposal", ["hmc", "nuts"])
def test_gradient_proposals_still_keep_gradients(proposal):
    state, _ = pysmc.SMCSampler(Normal(2), proposal=proposal, seed=0).run(16, 2)
    assert state.gradients
    np.testing.assert_allclose(state.log_pdf_grads, -state.positions)
