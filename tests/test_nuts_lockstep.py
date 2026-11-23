"""The lockstep NUTS builds the same trajectories as the recursive one-particle algorithm.

``recursive_nuts`` is the per-particle recursion that ``UnadjustedNUTSProposal`` used before it
was vectorised (Hoffman & Gelman 2014, Algorithm 3). The two draw their random numbers in a
different order, so with a real generator they agree only in distribution (the harness and
``test_nuts_invariance.py`` check that). With a generator whose uniform draws are constant,
both choose the same point: at u = 0 the last point in the slice and every new subtree that
has one; near u = 1 the first point in the slice. The trajectories, stopping depths and
acceptance statistics are deterministic, so the two implementations must agree on them exactly
(up to rounding).
"""

import numpy as np
import pytest

from pysmc.proposal.nuts import MAX_TREE_DEPTH, SliceSelection, UnadjustedNUTSProposal

DIM = 3
NUM_PARTICLES = 60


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


def recursive_nuts(target, x0, r0, grad0, step, inv_metric, rng, phi=1.0):
    """One-particle slice NUTS, as PySMC implemented it before #110."""

    def joint(x, r):
        return float(target.logpdf(x, phi=phi)[0]) - 0.5 * np.dot(r, inv_metric * r)

    def leapfrog(x, r, g, direction):
        r = r + (direction * step / 2) * g
        x = x + direction * step * (inv_metric * r)
        g = target.logpdfgrad(x, phi=phi)[0]
        return x, r + (direction * step / 2) * g, g

    def u_turn(xm, xp, rm, rp):
        return np.dot(xp - xm, rm) < 0 or np.dot(xp - xm, rp) < 0

    h0 = joint(x0, r0)
    log_u = h0 - rng.exponential(1)

    def build(x, r, g, direction, depth):
        if depth == 0:
            x1, r1, g1 = leapfrog(x, r, g, direction)
            j = joint(x1, r1)
            alpha = np.exp(j - h0)
            alpha = 0.0 if np.isnan(alpha) else min(1.0, alpha)
            return [x1, r1, g1, x1, r1, g1, x1, r1, int(log_u < j), log_u - 100 >= j, alpha, 1]
        t = build(x, r, g, direction, depth - 1)
        if not t[9]:
            if direction == -1:
                t2 = build(t[0], t[1], t[2], direction, depth - 1)
                t[0:3] = t2[0:3]
            else:
                t2 = build(t[3], t[4], t[5], direction, depth - 1)
                t[3:6] = t2[3:6]
            if rng.uniform() < t2[8] / max(t[8] + t2[8], 1):
                t[6:8] = t2[6:8]
            t[8] += t2[8]
            t[9] = t2[9] or u_turn(t[0], t[3], t[1], t[4])
            t[10] += t2[10]
            t[11] += t2[11]
        return t

    xm = xp = x = x0
    rm = rp = r = r0
    gm = gp = grad0
    n, depth = 1, 0
    while True:
        direction = 1 if rng.uniform(0, 1) < 0.5 else -1
        if direction == -1:
            t = build(xm, rm, gm, direction, depth)
            xm, rm, gm = t[0:3]
        else:
            t = build(xp, rp, gp, direction, depth)
            xp, rp, gp = t[3:6]
        if not t[9] and rng.uniform() < min(1.0, t[8] / n):
            x, r = t[6], t[7]
        n += t[8]
        depth += 1
        if t[9] or u_turn(xm, xp, rm, rp) or depth > MAX_TREE_DEPTH:
            break
    return x, r, t[10] / t[11], depth


@pytest.mark.parametrize("u", [0.0, 0.999], ids=["last-point-forwards", "first-point-backwards"])
@pytest.mark.parametrize("step_size", [0.05, 0.3, 1.5], ids=["small", "medium", "divergent"])
@pytest.mark.parametrize("metric", ["identity", "diagonal"])
def test_lockstep_matches_recursive_nuts(u, step_size, metric):
    target = Banana()
    gen = np.random.default_rng(1)
    inv_metric = np.ones(DIM) if metric == "identity" else np.array([0.5, 0.1, 4.0])
    x0 = gen.normal(size=(NUM_PARTICLES, DIM)) * [1.0, 1.0, 2.0]
    r0 = gen.normal(size=(NUM_PARTICLES, DIM)) / np.sqrt(inv_metric)
    grad0 = target.logpdfgrad(x0)
    # Per-particle step sizes, as the adaptive sampler uses
    steps = step_size * gen.uniform(0.5, 1.5, size=NUM_PARTICLES)

    nuts = UnadjustedNUTSProposal(target, steps, inv_metric=inv_metric, rng=ConstantRNG(u))
    x, r, acceptance, depth = nuts.sample_trajectories(x0, r0, grad0)[:4]

    for i in range(NUM_PARTICLES):
        xi, ri, acc_i, depth_i = recursive_nuts(
            target, x0[i], r0[i], grad0[i], steps[i], inv_metric, ConstantRNG(u)
        )
        assert depth[i] == depth_i, i
        np.testing.assert_allclose(x[i], xi, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(r[i], ri, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(acceptance[i], acc_i, rtol=1e-9)


def test_cases_cover_early_stops_and_long_trajectories():
    """The equivalence test exercises divergences, short trees and long trees."""
    target = Banana()
    gen = np.random.default_rng(1)
    x0 = gen.normal(size=(NUM_PARTICLES, DIM)) * [1.0, 1.0, 2.0]
    r0 = gen.normal(size=(NUM_PARTICLES, DIM))
    grad0 = target.logpdfgrad(x0)
    depths = {}
    for step in (0.05, 1.5):
        nuts = UnadjustedNUTSProposal(target, step, rng=ConstantRNG(0.0))
        depths[step] = nuts.sample_trajectories(x0, r0, grad0)[3]
    assert depths[0.05].max() >= 5
    assert depths[1.5].min() == 1  # diverged on the first step
    assert len(np.unique(depths[0.05])) > 1  # particles stop at different depths


def test_trajectory_length_is_capped():
    """A target that never makes a U-turn stops after MAX_TREE_DEPTH + 1 doublings."""

    class Flat:
        dim = 1

        def logpdf(self, x, phi=1.0):
            return np.zeros(len(np.atleast_2d(x)))

        def logpdfgrad(self, x, phi=1.0):
            return np.zeros_like(np.atleast_2d(x))

    nuts = UnadjustedNUTSProposal(Flat(), 0.1, rng=np.random.default_rng(0))
    x0 = np.zeros((4, 1))
    depth = nuts.sample_trajectories(x0, np.ones((4, 1)), np.zeros((4, 1)))[3]
    np.testing.assert_array_equal(depth, MAX_TREE_DEPTH + 1)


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


class UniformSelection(SliceSelection):
    """Uniform selection over the tree: every finite point counts, no energy-based stopping."""

    def log_slice(self, joint, rng):
        return np.zeros_like(joint)  # unused

    def leaf(self, joint, log_slice):
        finite = np.isfinite(joint)
        return finite.astype(int), ~finite

    def take_subtree(self, n_subtree, n_tree, rng):
        return rng.uniform(size=n_subtree.shape) < n_subtree / (n_subtree + n_tree)


class NothingCounts(UniformSelection):
    def leaf(self, joint, log_slice):
        return np.zeros(joint.shape, dtype=int), np.zeros(joint.shape, dtype=bool)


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

    # Uniform selection over the tree (the variant under "Future research") runs as a plug-in
    x, _, _, depth = run(UniformSelection(), 0.2)[:4]
    assert np.all(np.isfinite(x)) and np.all(depth >= 1)
    assert np.any(x != x0)
