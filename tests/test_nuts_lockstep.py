"""The lockstep NUTS builds the same trajectories as Stan's recursive one-particle algorithm.

``stan_nuts`` is a direct Python port of Stan's ``base_nuts`` (``transition`` and the recursive
``build_tree``, stan-dev/stan ``src/stan/mcmc/hmc/nuts/base_nuts.hpp``), with the point
weights of each selection rule: multinomial, exp(joint - joint0), as in Stan; slice, 1
inside the slice {joint > log u} and 0 outside; or uniform, 1 at every finite point, with
uniform rather than biased progressive sampling between the trajectory and each new subtree,
and no divergence other than a non-finite point. The two implementations draw their random
numbers in a different order, so with a real generator they agree only in distribution (the
harness and ``test_nuts_invariance.py`` check that). With a generator whose uniform draws are
constant, both choose the same point: at u = 0 the last point with nonzero weight (and every
valid subtree); for slice selection at u = 0.999, the first point in the slice; for uniform
selection at u = 0.999, the start point. Trajectories,
tree depths and acceptance statistics are deterministic, so the two must agree on them exactly
(up to rounding).

The reference extends forwards when u < 0.5, like PySMC (Stan uses u > 0.5), so that u = 0
and u = 0.999 exercise both directions.
"""

import numpy as np
import pytest

from pysmc.proposal.nuts import (
    MAX_TREE_DEPTH,
    MultinomialSelection,
    NUTSProposal,
    SliceSelection,
    UnadjustedNUTSProposal,
    UniformSelection,
)
from pysmc.random import ParticleRandom

DIM = 3
NUM_PARTICLES = 200


class Banana:
    """A curved 3-D target: x1 ~ N(0, 1), x2 | x1 ~ N(x1^2, 0.2^2), x3 ~ N(0, 4)."""

    dim = DIM

    def logpdf(self, x, phi=1.0):
        x = np.atleast_2d(x)
        lp = -0.5 * x[:, 0] ** 2 - 0.5 * ((x[:, 1] - x[:, 0] ** 2) / 0.2) ** 2 - x[:, 2] ** 2 / 8
        return phi * lp

    def logpdfgrad(self, x, phi=1.0):
        x = np.atleast_2d(x)
        resid = (x[:, 1] - x[:, 0] ** 2) / 0.04
        grad = np.stack([-x[:, 0] + 2 * x[:, 0] * resid, -resid, -x[:, 2] / 4], axis=1)
        return phi * grad


class ConstantRNG:
    """Every uniform draw is ``u`` and every exponential draw is ``e``."""

    def __init__(self, u, e=0.7):
        self.u, self.e = u, e

    def uniform(self, low=0.0, high=1.0, size=None):
        return self.u if size is None else np.full(size, self.u)

    def exponential(self, scale=1.0, size=None):
        return scale * self.e if size is None else np.full(size, scale * self.e)


class ConstantParticleRandom(ParticleRandom):
    """Keyed random numbers whose every uniform draw is ``u`` and exponential draw ``e``, so the
    proposal makes the same choices as the reference driven by :class:`ConstantRNG`."""

    def __init__(self, u, e=0.7):
        super().__init__(0)
        self.u, self.e = u, e

    def uniform(self, ids, k, site, sub=0, size=(), step=0):
        return np.full((len(ids), *np.atleast_1d(size).astype(int)), self.u)

    def exponential(self, ids, k, site, sub=0, size=(), step=0):
        return np.full((len(ids), *np.atleast_1d(size).astype(int)), self.e)


def stan_nuts(
    target,
    x0,
    p0,
    g0,
    step,
    inv_metric,
    rng,
    selection="slice",
    max_depth=MAX_TREE_DEPTH,
    max_delta_h=1000.0,
    slice_threshold=100.0,
):
    """One NUTS transition, ported line by line from Stan's base_nuts.

    Returns (x, p, accept_stat, depth). Joint log densities are -H.
    """

    def joint(x, p):
        return float(target.logpdf(x)[0]) - 0.5 * p @ (inv_metric * p)

    def evolve(z, sign):
        x, p, g = z
        p = p + (sign * step / 2) * g
        x = x + sign * step * (inv_metric * p)
        g = target.logpdfgrad(x)[0]
        return x, p + (sign * step / 2) * g, g

    def criterion(p_sharp_minus, p_sharp_plus, rho):
        return p_sharp_plus @ rho > 0 and p_sharp_minus @ rho > 0

    h0 = joint(x0, p0)
    log_u = h0 - rng.exponential(1.0)
    counters = {"n_leapfrog": 0, "sum_metro_prob": 0.0}

    def leaf_weight(j):
        """(log weight offset by H0, divergent)."""
        if selection == "multinomial":
            if np.isnan(j):
                return -np.inf, True
            return j - h0, h0 - j > max_delta_h
        if selection == "uniform":
            return (0.0, False) if np.isfinite(j) else (-np.inf, True)
        return (0.0 if log_u < j else -np.inf), log_u - slice_threshold >= j

    def build_tree(depth, z, sign):
        """Returns (valid, z, z_propose, p_sharp_beg, p_sharp_end, rho, p_beg, p_end, lsw)."""
        if depth == 0:
            z = evolve(z, sign)
            counters["n_leapfrog"] += 1
            j = joint(z[0], z[1])
            log_w, divergent = leaf_weight(j)
            metro = np.exp(j - h0)
            counters["sum_metro_prob"] += 0.0 if np.isnan(metro) else min(1.0, metro)
            p_sharp = inv_metric * z[1]
            return not divergent, z, z, p_sharp, p_sharp, z[1].copy(), z[1], z[1], log_w

        valid, z, prop_init, ps_beg, ps_init_end, rho_init, p_beg, p_init_end, lsw_init = (
            build_tree(depth - 1, z, sign)
        )
        if not valid:
            return (False, z, prop_init, None, None, None, None, None, None)
        valid, z, prop_final, ps_final_beg, ps_end, rho_final, p_final_beg, p_end, lsw_final = (
            build_tree(depth - 1, z, sign)
        )
        if not valid:
            return (False, z, prop_init, None, None, None, None, None, None)

        lsw_subtree = np.logaddexp(lsw_init, lsw_final)
        z_propose = prop_init
        if lsw_final > lsw_subtree:
            z_propose = prop_final
        else:
            with np.errstate(invalid="ignore"):
                accept_prob = np.exp(lsw_final - lsw_subtree)
            if rng.uniform() < accept_prob:
                z_propose = prop_final

        rho_subtree = rho_init + rho_final
        persist = criterion(ps_beg, ps_end, rho_subtree)
        persist &= criterion(ps_beg, ps_final_beg, rho_init + p_final_beg)
        persist &= criterion(ps_init_end, ps_end, rho_final + p_init_end)
        return persist, z, z_propose, ps_beg, ps_end, rho_subtree, p_beg, p_end, lsw_subtree

    z_fwd = z_bck = z_sample = (x0, p0, g0)
    p_fwd_fwd = p_fwd_bck = p_bck_fwd = p_bck_bck = p0
    ps0 = inv_metric * p0
    ps_fwd_fwd = ps_fwd_bck = ps_bck_fwd = ps_bck_bck = ps0
    rho = p0.copy()
    log_sum_weight = 0.0
    depth = 0
    while depth < max_depth:
        if rng.uniform() < 0.5:
            rho_bck = rho
            p_bck_fwd, ps_bck_fwd = p_fwd_fwd, ps_fwd_fwd
            valid, z_fwd, z_propose, ps_fwd_bck, ps_fwd_fwd, rho_fwd, p_fwd_bck, p_fwd_fwd, lsw = (
                build_tree(depth, z_fwd, 1)
            )
        else:
            rho_fwd = rho
            p_fwd_bck, ps_fwd_bck = p_bck_bck, ps_bck_bck
            valid, z_bck, z_propose, ps_bck_fwd, ps_bck_bck, rho_bck, p_bck_fwd, p_bck_bck, lsw = (
                build_tree(depth, z_bck, -1)
            )
        if not valid:
            break
        depth += 1
        if selection == "uniform":
            # Uniform progressive sampling: in proportion to the numbers of points
            if rng.uniform() < np.exp(lsw - np.logaddexp(log_sum_weight, lsw)):
                z_sample = z_propose
        elif lsw > log_sum_weight:
            z_sample = z_propose
        elif rng.uniform() < np.exp(lsw - log_sum_weight):
            z_sample = z_propose
        log_sum_weight = np.logaddexp(log_sum_weight, lsw)

        rho = rho_bck + rho_fwd
        persist = criterion(ps_bck_bck, ps_fwd_fwd, rho)
        persist &= criterion(ps_bck_bck, ps_fwd_bck, rho_bck + p_fwd_bck)
        persist &= criterion(ps_bck_fwd, ps_fwd_fwd, rho_fwd + p_bck_fwd)
        if not persist:
            break

    accept_stat = counters["sum_metro_prob"] / counters["n_leapfrog"]
    return z_sample[0], z_sample[1], accept_stat, depth


def starts(seed, inv_metric, step_size):
    target = Banana()
    gen = np.random.default_rng(seed)
    x0 = gen.normal(size=(NUM_PARTICLES, DIM)) * [1.0, 1.0, 2.0]
    r0 = gen.normal(size=(NUM_PARTICLES, DIM)) / np.sqrt(inv_metric)
    # Per-particle step sizes, as the adaptive sampler uses
    steps = step_size * gen.uniform(0.5, 1.5, size=NUM_PARTICLES)
    return target, x0, r0, target.logpdfgrad(x0), steps


CONSTANT_DRAWS = [
    pytest.param("slice", 0.0, id="slice-u0-forwards"),
    pytest.param("slice", 0.999, id="slice-u0.999-backwards"),
    pytest.param("multinomial", 0.0, id="multinomial-u0-forwards"),
    pytest.param("uniform", 0.0, id="uniform-u0-forwards"),
    pytest.param("uniform", 0.999, id="uniform-u0.999-backwards"),
]


@pytest.mark.parametrize(("selection", "u"), CONSTANT_DRAWS)
@pytest.mark.parametrize("step_size", [0.05, 0.3, 1.5], ids=["small", "medium", "large"])
@pytest.mark.parametrize("metric", ["identity", "diagonal"])
@pytest.mark.parametrize("max_depth", [MAX_TREE_DEPTH, 3])
def test_lockstep_matches_stan(selection, u, step_size, metric, max_depth):
    inv_metric = np.ones(DIM) if metric == "identity" else np.array([0.5, 0.1, 4.0])
    target, x0, r0, grad0, steps = starts(1, inv_metric, step_size)
    nuts = UnadjustedNUTSProposal(
        target,
        steps,
        inv_metric=inv_metric,
        selection=selection,
        max_tree_depth=max_depth,
        rng=ConstantParticleRandom(u),
    )
    x, r, acceptance, depth = nuts.sample_trajectories(x0, r0, grad0)[:4]

    for i in range(NUM_PARTICLES):
        xi, ri, acc_i, depth_i = stan_nuts(
            target,
            x0[i],
            r0[i],
            grad0[i],
            steps[i],
            inv_metric,
            ConstantRNG(u),
            selection=selection,
            max_depth=max_depth,
        )
        assert depth[i] == depth_i, i
        np.testing.assert_allclose(x[i], xi, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(r[i], ri, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(acceptance[i], acc_i, rtol=1e-9)


def test_multinomial_weights_and_divergence():
    rule = MultinomialSelection()
    joint0 = np.zeros(4)
    log_w, diverged = rule.leaf(
        np.array([0.5, -2.0, -1001.0, np.nan]), rule.reference(joint0, None)
    )
    np.testing.assert_array_equal(log_w, [0.5, -2.0, -1001.0, -np.inf])
    np.testing.assert_array_equal(diverged, [False, False, True, True])


def test_uniform_weights_and_divergence():
    """Every finite point has weight 1, whatever its energy; only a non-finite point diverges."""
    rule = UniformSelection()
    joint = np.array([0.5, -2.0, -1e6, np.nan, np.inf, -np.inf])
    log_w, diverged = rule.leaf(joint, rule.reference(np.zeros(6), None))
    np.testing.assert_array_equal(log_w, [0.0, 0.0, 0.0, -np.inf, -np.inf, -np.inf])
    np.testing.assert_array_equal(diverged, [False, False, False, True, True, True])


def test_uniform_progressive_sampling_is_in_proportion_to_the_numbers_of_points():
    """Taking a subtree of 4 points over a trajectory of 4 has probability 1/2 (biased
    progressive sampling would take it with probability 1)."""
    rule = UniformSelection()
    draws = ParticleRandom(0).draws(np.arange(200_000))
    take = rule.take_subtree(np.full(200_000, np.log(4.0)), np.full(200_000, np.log(4.0)), draws)
    assert abs(take.mean() - 0.5) < 0.005
    draws = ParticleRandom(0).draws(np.arange(200_000))
    take = rule.take_subtree(np.full(200_000, np.log(1.0)), np.full(200_000, np.log(3.0)), draws)
    assert abs(take.mean() - 0.25) < 0.005


def test_selection_can_be_named():
    target = Banana()
    # The unadjusted move selects uniformly; the pi-invariant one by slice sampling
    assert isinstance(UnadjustedNUTSProposal(target).selection, UniformSelection)
    assert isinstance(NUTSProposal(target).selection, SliceSelection)
    assert not isinstance(NUTSProposal(target).selection, MultinomialSelection)
    for name, cls in (("slice", SliceSelection), ("multinomial", MultinomialSelection)):
        assert isinstance(UnadjustedNUTSProposal(target, selection=name).selection, cls)
        assert isinstance(NUTSProposal(target, selection=name).selection, cls)
    with pytest.raises(ValueError, match="Unknown selection"):
        UnadjustedNUTSProposal(target, selection="random")


@pytest.mark.parametrize("selection", ["uniform", UniformSelection()])
def test_pi_invariant_nuts_refuses_uniform_selection(selection):
    with pytest.raises(ValueError, match="uniform selection is the unadjusted move"):
        NUTSProposal(Banana(), selection=selection)


def test_cases_cover_early_stops_and_long_trajectories():
    """The equivalence test exercises divergences, short trees and long trees."""
    target = Banana()
    gen = np.random.default_rng(1)
    x0 = gen.normal(size=(NUM_PARTICLES, DIM)) * [1.0, 1.0, 2.0]
    r0 = gen.normal(size=(NUM_PARTICLES, DIM))
    grad0 = target.logpdfgrad(x0)
    depths = {}
    for step in (0.05, 1.5):
        nuts = UnadjustedNUTSProposal(
            target, step, selection="slice", rng=ConstantParticleRandom(0.0)
        )
        depths[step] = nuts.sample_trajectories(x0, r0, grad0)[3]
    assert depths[0.05].max() >= 5
    assert depths[1.5].min() == 0  # diverged on the first step: no valid doubling
    assert len(np.unique(depths[0.05])) > 1  # particles stop at different depths


class Flat:
    """A flat target: trajectories never make a U-turn."""

    dim = 1

    def logpdf(self, x, phi=1.0):
        return np.zeros(len(np.atleast_2d(x)))

    def logpdfgrad(self, x, phi=1.0):
        return np.zeros_like(np.atleast_2d(x))


@pytest.mark.parametrize("max_tree_depth", [None, 1, 4])
def test_trajectory_length_is_capped(max_tree_depth):
    """A trajectory that never makes a U-turn doubles max_tree_depth times (10 by default), so
    it has 2 ** max_tree_depth - 1 leapfrog steps, as in Stan."""
    kwargs = {} if max_tree_depth is None else {"max_tree_depth": max_tree_depth}
    nuts = UnadjustedNUTSProposal(Flat(), 0.1, rng=np.random.default_rng(0), **kwargs)
    x0 = np.zeros((4, 1))
    _, _, acceptance, depth, _, _ = nuts.sample_trajectories(x0, np.ones((4, 1)), np.zeros((4, 1)))
    expected = MAX_TREE_DEPTH if max_tree_depth is None else max_tree_depth
    np.testing.assert_array_equal(depth, expected)
    np.testing.assert_array_equal(acceptance, 1.0)


def test_max_tree_depth_reaches_the_samplers():
    import pysmc

    sampler = pysmc.SMCSampler(
        Banana(), proposal="nuts", proposal_args={"step_size": 0.3, "max_tree_depth": 3}, seed=0
    )
    assert sampler.forward_kernel.max_tree_depth == 3


@pytest.mark.parametrize("value", [0, -1, 2.5, True])
def test_max_tree_depth_is_validated(value):
    with pytest.raises(ValueError, match="max_tree_depth"):
        UnadjustedNUTSProposal(Banana(), max_tree_depth=value)


@pytest.mark.parametrize("cls", [SliceSelection, MultinomialSelection])
def test_divergence_threshold_is_configurable(cls):
    assert cls().divergence_threshold == (100.0 if cls is SliceSelection else 1000.0)
    rule = cls(divergence_threshold=5.0)
    reference = rule.reference(np.zeros(2), ConstantRNG(0.0, e=0.0))
    _, diverged = rule.leaf(np.array([-4.0, -6.0]), reference)
    np.testing.assert_array_equal(diverged, [False, True])
    with pytest.raises(ValueError, match="divergence_threshold"):
        cls(divergence_threshold=0.0)


def test_single_row_targets_returning_scalars_are_supported():
    """SciPy frozen distributions return a scalar log density for a single row."""
    from scipy.stats import multivariate_normal

    class ScipyGaussian:
        dim = 2

        def logpdf(self, x, phi=1.0):
            return phi * multivariate_normal(np.zeros(2), np.eye(2)).logpdf(x)

        def logpdfgrad(self, x, phi=1.0):
            return -phi * np.asarray(x)

    nuts = UnadjustedNUTSProposal(ScipyGaussian(), 0.4, rng=np.random.default_rng(0))
    x0 = np.array([[0.3, -0.2]])
    x, r, acceptance, depth, lp, g = nuts.sample_trajectories(x0, np.array([[1.0, 0.5]]), -x0)
    assert x.shape == (1, 2) and r.shape == (1, 2)
    assert acceptance.shape == (1,) and depth.shape == (1,)
    assert lp.shape == (1,) and g.shape == (1, 2)


class NothingCounts(UniformSelection):
    def leaf(self, joint, reference):
        return np.full(joint.shape, -np.inf), np.zeros(joint.shape, dtype=bool)


def test_selection_rule_is_pluggable():
    target = Banana()
    gen = np.random.default_rng(0)
    x0 = gen.normal(size=(200, DIM))
    r0 = gen.normal(size=(200, DIM))
    grad0 = target.logpdfgrad(x0)

    def run(selection, step):
        nuts = UnadjustedNUTSProposal(
            target, step, selection=selection, rng=np.random.default_rng(1)
        )
        return nuts.sample_trajectories(x0, r0, grad0)

    # A rule that counts no point never moves
    np.testing.assert_array_equal(run(NothingCounts(), 0.2)[0], x0)

    # A rule object is used as given
    x, _, _, depth = run(UniformSelection(), 0.2)[:4]
    assert np.all(np.isfinite(x)) and np.all(depth >= 1)
    assert np.any(x != x0)
