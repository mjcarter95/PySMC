"""Change-point selection of the iterations to recycle."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

import pysmc
from pysmc.recycling import ChangePointSelection, ESSRecycling, NCRecycling
from pysmc.recycling.selection import create_iteration_selection
from pysmc.target.base import TargetBase


def stationary(level, spread, length, seed=0):
    return level + spread * np.random.default_rng(seed).normal(size=length)


@pytest.mark.parametrize("scale", [1e-3, 1.0, 50.0, 1e6])
def test_a_stationary_sequence_has_no_change_point_at_any_scale(scale):
    # The old Gaussian-density test flagged every iteration once the spread exceeded ~40.
    selection = ChangePointSelection()
    for seed in range(20):
        constants = stationary(10 * scale, scale, 100, seed)
        assert selection.change_point(constants) == 0


def test_alternating_ess_is_stationary():
    # ESS after resampling every other iteration alternates between two levels
    constants = np.tile([640.0, 410.0], 30) + stationary(0.0, 15.0, 60)
    assert ChangePointSelection().change_point(constants) == 0


@pytest.mark.parametrize("scale", [1e-3, 1.0, 1e6])
def test_a_step_is_found_where_it_starts(scale):
    constants = np.concatenate([stationary(1.0, 0.1, 8), stationary(600.0, 30.0, 30, 1)]) * scale
    assert ChangePointSelection().change_point(constants) == 8
    np.testing.assert_array_equal(ChangePointSelection()(constants), np.arange(38) >= 8)


def test_the_new_level_does_not_hide_its_own_change():
    # A climbing, then alternating, ESS: once it is in the history the new level inflates the
    # standard deviation, so the run is measured against the history before it began.
    constants = np.array([1.8, 1.3, 1.0, 1.8, 5.3, 7.5, 3.9, 248, 642, 410, 628, 408, 647, 429])
    # The early wobble (1 to 7) is within the prediction interval of a short history; the
    # change is the jump to 248. Measured against the growing history, no change was found.
    assert ChangePointSelection().change_point(constants) == 7


def test_patience_ignores_isolated_outliers():
    constants = stationary(100.0, 1.0, 40)
    constants[[10, 20, 21]] = 500.0
    assert ChangePointSelection(patience=3).change_point(constants) == 0
    assert ChangePointSelection(patience=2).change_point(constants) == 20


def test_identical_constants_then_any_change():
    constants = np.array([5.0] * 6 + [5.5] * 6)
    assert ChangePointSelection().change_point(constants) == 6


def test_non_finite_constants_break_a_run():
    before = stationary(1.0, 0.1, 6)
    assert ChangePointSelection().change_point(np.r_[before, 50.0, 50.0, 50.0]) == 6
    assert ChangePointSelection().change_point(np.r_[before, 50.0, 50.0, np.nan]) == 0


def test_short_sequences_select_everything():
    for length in range(5):
        assert ChangePointSelection()(np.arange(length, dtype=float)).all()


def test_invalid_arguments():
    with pytest.raises(ValueError):
        ChangePointSelection(patience=0)
    with pytest.raises(ValueError):
        ChangePointSelection(min_history=1)
    with pytest.raises(ValueError, match="all, change_point"):
        create_iteration_selection("pareto")


def test_dropped_iterations_get_zero_combination_weight():
    constants = np.concatenate([stationary(1.0, 0.1, 8), stationary(600.0, 30.0, 12, 1)])
    weights = ESSRecycling(iteration_selection=ChangePointSelection()).combination_weights(
        constants
    )
    assert np.all(weights[:8] == 0)
    np.testing.assert_allclose(weights[8:], constants[8:] / constants[8:].sum())
    # Log constants: a softmax over the selected iterations
    log_weights = NCRecycling(iteration_selection=ChangePointSelection()).combination_weights(
        np.log(constants)
    )
    assert np.all(log_weights[:8] == 0)
    np.testing.assert_allclose(log_weights[8:], constants[8:] / constants[8:].sum())


class Posterior(TargetBase):
    """N(0, I) prior times N(x; (1, -0.5), 0.5 I): posterior N((2/3, -1/3), I / 3)."""

    def __init__(self):
        self.dim = 2

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        return -0.5 * np.sum(x**2, axis=-1) - np.sum((x - [1.0, -0.5]) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        x = np.asarray(x)
        return -x - 2 * (x - [1.0, -0.5])


def test_a_far_start_is_dropped_through_the_api():
    far = multivariate_normal(np.full(2, 8.0), 0.1 * np.eye(2))
    sampler = pysmc.SMCSampler(
        Posterior(),
        "rw",
        {"cov": 0.3},
        lkernel="gaussian_approximation",
        recycling_scheme="ess",
        seed=1,
        initial_distribution=far,
        iteration_selection="change_point",
    )
    assert isinstance(sampler.recycling.iteration_selection, ChangePointSelection)
    _, stats = sampler.run(500, 30)
    change = sampler.recycling.iteration_selection.change_point(stats.recycling_constants)
    assert 2 <= change <= 10
    weights = sampler.recycling.combination_weights(stats.recycling_constants)
    assert np.all(weights[:change] == 0)
    np.testing.assert_allclose(stats.recycled_mean_estimate[-1], [2 / 3, -1 / 3], atol=0.05)


@pytest.mark.parametrize("api", ["SMCSampler", "TemperedSMCSampler", "AdaptiveSMCSampler"])
def test_every_recycling_sampler_takes_the_option(api):
    sampler = getattr(pysmc, api)(
        Posterior(), recycling_scheme="ess", seed=0, iteration_selection="change_point"
    )
    assert isinstance(sampler.recycling.iteration_selection, ChangePointSelection)
    default = getattr(pysmc, api)(Posterior(), recycling_scheme="ess", seed=0)
    assert default.recycling.iteration_selection is None
