"""Seeding: ``set_seed`` handles ``seed=0``, separates MPI ranks, and every sampler uses it."""

import numpy as np
import pytest

import pysmc
from pysmc.api import set_seed
from pysmc.executor.sequential import SequentialExecutor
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


@pytest.mark.parametrize("seed", [0, 1, 12345])
def test_set_seed_is_deterministic(seed):
    assert np.array_equal(set_seed(seed).uniform(size=8), set_seed(seed).uniform(size=8))


def test_set_seed_zero_is_seeded():
    # seed=0 used to fall through to a time-based seed.
    assert np.array_equal(set_seed(0).uniform(size=8), np.random.default_rng(0).uniform(size=8))


def test_set_seed_none_is_unseeded():
    assert not np.array_equal(set_seed(None).uniform(size=8), set_seed(None).uniform(size=8))


def test_set_seed_single_process_matches_default_rng():
    # A single process keeps the plain default_rng(seed) stream, so sequential results are
    # unchanged by per-rank seeding.
    expected = np.random.default_rng(7).uniform(size=8)
    assert np.array_equal(set_seed(7, SequentialExecutor()).uniform(size=8), expected)


def test_set_seed_gives_each_rank_its_own_reproducible_stream():
    draws = [set_seed(0, FakeRankExecutor(rank)).uniform(size=8) for rank in range(4)]
    again = [set_seed(0, FakeRankExecutor(rank)).uniform(size=8) for rank in range(4)]

    for a, b in zip(draws, again, strict=True):
        assert np.array_equal(a, b)
    for i in range(4):
        for j in range(i + 1, 4):
            assert not np.array_equal(draws[i], draws[j])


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
    assert np.array_equal(sampler.rng.uniform(size=8), set_seed(0).uniform(size=8))


def test_samplers_seed_by_rank():
    sampler = pysmc.SMCSampler(StandardNormal(), executor=FakeRankExecutor(rank=2), seed=0)
    expected = set_seed(0, FakeRankExecutor(rank=2)).uniform(size=8)
    assert np.array_equal(sampler.rng.uniform(size=8), expected)


def test_adaptive_sampler_seed_zero_is_reproducible():
    _, first = pysmc.AdaptiveSMCSampler(StandardNormal(), seed=0).run(64, 3)
    _, second = pysmc.AdaptiveSMCSampler(StandardNormal(), seed=0).run(64, 3)
    assert np.array_equal(first.mean_estimate, second.mean_estimate)
    assert np.array_equal(first.variance_estimate, second.variance_estimate)
