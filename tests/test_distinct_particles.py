"""Distinct particles: the count, the merged ESS, the statistic and the end-of-run warning."""

import warnings

import numpy as np
import pytest

import pysmc
from pysmc.executor.sequential import SequentialExecutor
from pysmc.postprocessing.distinct import distinct_ess, num_distinct, row_keys

SEQ = SequentialExecutor()


def test_row_keys_separate_low_entropy_rows():
    # Floats that differ only in their exponent or sign bits must not collide.
    values = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 0.5, -1.0, -2.0, 1e-300, 1e300, np.inf, -np.inf])
    rows = np.array(np.meshgrid(values, values, values)).reshape(3, -1).T
    assert len(np.unique(row_keys(rows))) == len(rows)


def test_signed_zeros_are_one_particle():
    assert num_distinct(np.array([[0.0, 1.0], [-0.0, 1.0]]), SEQ) == 1


def test_distinct_ess_merges_copies():
    counts = [1, 1, 2, 4, 8]
    positions = np.repeat(np.random.default_rng(0).normal(size=(5, 2)), counts, axis=0)
    ess, ess_distinct, n = distinct_ess(positions, np.full(16, 1 / 16), SEQ)
    assert ess == pytest.approx(16)
    assert n == 5 == num_distinct(positions, SEQ)
    assert ess_distinct == pytest.approx(1 / np.sum((np.array(counts) / 16) ** 2))


class Normal:
    dim = 2

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum(np.asarray(x) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -phi * np.asarray(x)


@pytest.mark.parametrize(
    "api", [pysmc.MCMCSampler, pysmc.SMCSampler, pysmc.AdaptiveSMCSampler, pysmc.TemperedSMCSampler]
)
def test_every_sampler_records_the_count_by_default(api):
    _, stats = api(Normal(), seed=0).run(64, 3)
    assert np.all((stats.num_distinct >= 1) & (stats.num_distinct <= 64))


@pytest.mark.parametrize("api", [pysmc.SMCSampler, pysmc.TemperedSMCSampler])
def test_the_count_can_be_turned_off(api):
    _, stats = api(Normal(), seed=0).run(64, 3, distinct_particles=False)
    assert np.all(np.isnan(stats.num_distinct))


def stuck_sampler():
    # A random walk with a huge step: every move is rejected, so resampling at every
    # iteration leaves copies of fewer and fewer particles.
    return pysmc.TemperedSMCSampler(Normal(), "rw", {"cov": 1e8}, seed=0, resampling_threshold=1.0)


def test_a_run_with_few_distinct_particles_is_flagged():
    match = r"of the 64 final particles \(\d+%\) are distinct, below distinct_threshold = 0.25"
    with pytest.warns(UserWarning, match=match):
        _, stats = stuck_sampler().run(64, 10)
    assert stats.num_distinct[-1] < 16


def test_no_warning_when_the_count_is_off():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stuck_sampler().run(64, 10, distinct_particles=False)


def test_a_healthy_run_is_not_flagged():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, stats = pysmc.SMCSampler(Normal(), seed=0).run(64, 5)
    assert stats.num_distinct[-1] == 64


def test_distinct_threshold_zero_never_flags():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, stats = stuck_sampler().run(64, 10, distinct_threshold=0.0)
    assert stats.num_distinct[-1] < 16  # still recorded


def test_distinct_threshold_one_flags_any_copies():
    # Resampling every iteration with an RW move that sometimes rejects leaves some copies.
    sampler = pysmc.TemperedSMCSampler(Normal(), "rw", seed=0, resampling_threshold=1.0)
    with pytest.warns(UserWarning, match="distinct_threshold = 1"):
        _, stats = sampler.run(64, 5, distinct_threshold=1.0)
    assert stats.num_distinct[-1] < 64


def test_a_custom_distinct_threshold_is_used():
    _, stats = stuck_sampler().run(64, 10, distinct_threshold=0.0)
    fraction = stats.num_distinct[-1] / 64
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        stuck_sampler().run(64, 10, distinct_threshold=fraction)  # not below itself
    with pytest.warns(UserWarning, match="distinct_threshold"):
        stuck_sampler().run(64, 10, distinct_threshold=min(1.0, fraction + 0.05))


@pytest.mark.parametrize("threshold", [-0.1, 1.5, True])
def test_distinct_threshold_outside_unit_interval_is_rejected(threshold):
    with pytest.raises(ValueError, match="distinct_threshold must be in"):
        pysmc.SMCSampler(Normal(), seed=0).run(64, 2, distinct_threshold=threshold)
