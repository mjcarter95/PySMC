"""The statistics record the true acceptance rate and when the particles were resampled."""

import numpy as np
import pytest

import pysmc
from pysmc.executor.sequential import SequentialExecutor
from pysmc.smc_sampler import mean_acceptance
from pysmc.state import SMCState
from pysmc.target.base import TargetBase

NUM_SAMPLES = 64


class StandardNormal(TargetBase):
    def __init__(self, dim=2):
        self.dim = dim

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum(np.asarray(x) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -phi * x


class ShiftedNormal(StandardNormal):
    """N(3, I): far enough from the N(0, I) initial particles that the weights degenerate and
    the samplers resample."""

    def logpdf(self, x, phi=1.0):
        return super().logpdf(np.asarray(x) - 3.0, phi)

    def logpdfgrad(self, x, phi=1.0):
        return super().logpdfgrad(np.asarray(x) - 3.0, phi)


class TwoProcessExecutor(SequentialExecutor):
    """Pretends to be one of two processes, each holding identical particles."""

    def __init__(self):
        super().__init__()
        self.num_procs = 2

    def sum(self, x):
        return 2 * x


# --- Acceptance rate ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("proposal", "small", "large"),
    [("rw", {"cov": 0.05}, {"cov": 50.0}), ("hmc", {"step_size": 0.1}, {"step_size": 2.5})],
)
def test_acceptance_falls_as_the_step_grows(proposal, small, large):
    def acceptance(args):
        sampler = pysmc.MCMCSampler(StandardNormal(), proposal=proposal, proposal_args=args, seed=0)
        _, stats = sampler.run(NUM_SAMPLES, 10)
        return stats.acceptance_rate

    small_rate, large_rate = acceptance(small), acceptance(large)
    assert np.all((0 <= small_rate) & (small_rate <= 1))
    assert np.all((0 <= large_rate) & (large_rate <= 1))
    assert small_rate.mean() > 0.8
    assert large_rate.mean() < 0.3


@pytest.mark.parametrize("proposal", ["rw", "hmc"])
def test_unadjusted_proposals_record_every_move_as_taken(proposal):
    _, stats = pysmc.SMCSampler(StandardNormal(), proposal=proposal, seed=0).run(NUM_SAMPLES, 5)
    np.testing.assert_array_equal(stats.acceptance_rate, 1.0)


@pytest.mark.parametrize("selection", ["uniform", "slice", "multinomial"])
def test_nuts_records_its_own_acceptance_statistic(selection):
    sampler = pysmc.SMCSampler(
        StandardNormal(),
        proposal="nuts",
        proposal_args={"step_size": 1.5, "selection": selection},
        seed=0,
    )
    _, stats = sampler.run(NUM_SAMPLES, 3)
    assert np.all((0 < stats.acceptance_rate) & (stats.acceptance_rate < 1))


@pytest.mark.parametrize("proposal", ["rw", "hmc", "nuts"])
def test_tempered_sampler_records_acceptance(proposal):
    sampler = pysmc.TemperedSMCSampler(
        StandardNormal(),
        proposal=proposal,
        proposal_args={"cov": 50.0} if proposal == "rw" else {"step_size": 2.5},
        seed=0,
    )
    _, stats = sampler.run(NUM_SAMPLES, 5)
    assert np.all((0 <= stats.acceptance_rate) & (stats.acceptance_rate < 1))


def test_acceptance_rate_is_sized_per_process():
    state = SMCState(StandardNormal(), 64, executor=TwoProcessExecutor())
    assert state.acceptance_rate.shape == (32,)


def test_mean_acceptance_averages_over_all_processes():
    state = SMCState(StandardNormal(), 64, executor=TwoProcessExecutor())
    state.acceptance_rate = np.r_[np.ones(8), np.zeros(24)]
    # Both processes hold 8 accepted moves out of 32, so the global rate is 16 / 64.
    assert mean_acceptance(state, state.executor) == pytest.approx(0.25)


# --- Resampling --------------------------------------------------------------------------------


def run_fixed(proposal, threshold=0.5, num_iters=10, seed=0):
    sampler = pysmc.SMCSampler(
        ShiftedNormal(), proposal=proposal, seed=seed, resampling_threshold=threshold
    )
    _, stats = sampler.run(NUM_SAMPLES, num_iters)
    return stats


@pytest.mark.parametrize("proposal", ["rw", "hmc"])
def test_resampled_follows_the_ess_of_the_previous_iteration(proposal):
    stats = run_fixed(proposal, num_iters=20, seed=1)
    # Resampling before iteration k happens exactly when the ESS at k - 1 was below N / 2.
    np.testing.assert_array_equal(stats.resampled[1:], stats.ess[:-1] < 0.5 * NUM_SAMPLES)
    assert stats.resampled.any() and not stats.resampled.all()  # the test needs both outcomes


def test_threshold_one_resamples_every_iteration():
    assert run_fixed("rw", threshold=1.0).resampled.all()


def test_threshold_zero_never_resamples():
    assert not run_fixed("rw", threshold=0.0).resampled.any()


def test_adaptive_sampler_records_resampling_in_both_phases():
    _, stats = pysmc.AdaptiveSMCSampler(ShiftedNormal(), seed=0).run(NUM_SAMPLES, 5)
    # The adaptation phase resamples after its estimates and the sampling phase before them, so
    # in both phases the particles are resampled between iterations k - 1 and k exactly when the
    # ESS at k - 1 was below N / 2.
    np.testing.assert_array_equal(stats.resampled[1:], stats.ess[:-1] < 0.5 * NUM_SAMPLES)
    assert stats.resampled.any()


class SharpPosterior(StandardNormal):
    """Prior N(0, I) and a sharp likelihood centred at 3, so tempering degenerates the weights."""

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        return -0.5 * np.sum(x**2, axis=-1) - 0.5 * phi * np.sum((x - 3.0) ** 2, axis=-1) / 0.1

    def logpdfgrad(self, x, phi=1.0):
        return -np.asarray(x) - phi * (np.asarray(x) - 3.0) / 0.1


@pytest.mark.parametrize("proposal", ["rw", "hmc"])
def test_tempered_resampled_matches_the_ess(proposal):
    sampler = pysmc.TemperedSMCSampler(
        SharpPosterior(), proposal=proposal, tempering_scheme="linear", seed=0
    )
    _, stats = sampler.run(NUM_SAMPLES, 10)
    # The tempered sampler resamples after reweighting, and its accept/reject moves leave the
    # weights unchanged. So a resampled iteration ends with ESS = N, and any other with an ESS of
    # at least N / 2.
    np.testing.assert_allclose(stats.ess[stats.resampled], NUM_SAMPLES)
    assert np.all(stats.ess[~stats.resampled] >= 0.5 * NUM_SAMPLES)
    assert stats.resampled.dtype == bool
    assert stats.resampled.any()
