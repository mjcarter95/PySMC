"""Seeding: ``set_seed`` handles ``seed=0``, separates MPI ranks, and every sampler uses it."""

import numpy as np
import pytest

import pysmc
from pysmc.api import set_seed
from pysmc.executor.sequential import SequentialExecutor
from pysmc.random import ParticleRandom, Site
from pysmc.state import SMCState
from pysmc.target.base import TargetBase


class StandardNormal(TargetBase):
    def __init__(self, dim=2):
        self.dim = dim

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum(np.asarray(x) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -phi * x


class FakeRankExecutor(SequentialExecutor):
    """Reports a rank and process count, so per-rank seeding can be tested without MPI."""

    def __init__(self, rank, num_procs=4):
        super().__init__()
        self.rank = rank
        self.num_procs = num_procs


@pytest.mark.parametrize("seed", [0, 1, 12345, 2**64 - 1])
def test_set_seed_is_deterministic(seed):
    ids = np.arange(8)
    a = set_seed(seed).draws(ids).uniform(Site.ACCEPT)
    b = set_seed(seed).draws(ids).uniform(Site.ACCEPT)
    assert set_seed(seed).seed == seed
    assert np.array_equal(a, b)


def test_set_seed_zero_is_seeded():
    # seed=0 used to fall through to a time-based seed.
    assert set_seed(0).seed == 0


def test_set_seed_none_is_unseeded():
    ids = np.arange(8)
    a, b = set_seed(None), set_seed(None)
    assert a.seed != b.seed
    assert not np.array_equal(a.draws(ids).uniform(Site.ACCEPT), b.draws(ids).uniform(Site.ACCEPT))


def test_every_rank_shares_the_seed_and_draws_by_particle_id():
    # The draws are keyed by global particle id, so one seed serves every rank: rank 2 of 4
    # holds particles 8..11 and draws what a single process draws for them.
    assert all(set_seed(0, FakeRankExecutor(rank)).seed == 0 for rank in range(4))
    state = SMCState(StandardNormal(), 16, FakeRankExecutor(rank=2))
    np.testing.assert_array_equal(state.particle_ids, np.arange(8, 12))
    on_rank = set_seed(0, FakeRankExecutor(2)).draws(state.particle_ids).normal(Site.MOMENTUM)
    alone = set_seed(0).draws(np.arange(16)).normal(Site.MOMENTUM)
    np.testing.assert_array_equal(on_rank, alone[8:12])


@pytest.mark.parametrize(
    "make_sampler",
    [
        lambda: pysmc.MCMCSampler(StandardNormal(), seed=0),
        lambda: pysmc.SMCSampler(StandardNormal(), seed=0),
        lambda: pysmc.TemperedSMCSampler(StandardNormal(), seed=0),
        lambda: pysmc.AdaptiveSMCSampler(StandardNormal(), seed=0),
    ],
    ids=["mcmc", "smc", "tempered", "adaptive"],
)
def test_samplers_seed_through_set_seed(make_sampler):
    sampler = make_sampler()
    assert isinstance(sampler.rng, ParticleRandom)
    assert sampler.rng.seed == 0


def test_adaptive_sampler_seed_zero_is_reproducible():
    _, first = pysmc.AdaptiveSMCSampler(StandardNormal(), seed=0).run(64, 3)
    _, second = pysmc.AdaptiveSMCSampler(StandardNormal(), seed=0).run(64, 3)
    assert np.array_equal(first.mean_estimate, second.mean_estimate)
    assert np.array_equal(first.variance_estimate, second.variance_estimate)
