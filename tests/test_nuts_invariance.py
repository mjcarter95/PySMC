"""NUTS used as an MCMC kernel must leave its target distribution invariant."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from pysmc.proposal.nuts import NUTSProposal, UnadjustedNUTSProposal
from pysmc.state import SMCState

MEAN = np.array([0.5, -1.0])
COV = np.array([[0.5, 0.2], [0.2, 0.3]])
PRECISION = np.linalg.inv(COV)
NUM_PARTICLES = 10_000
Z_THRESHOLD = 4.0


class Gaussian:
    dim = 2

    def logpdf(self, x, phi=1.0):
        return phi * multivariate_normal(MEAN, COV).logpdf(np.asarray(x))

    def logpdfgrad(self, x, phi=1.0):
        return -phi * (np.asarray(x) - MEAN) @ PRECISION


def exact_state(target, rng):
    state = SMCState(target, NUM_PARTICLES)
    state.positions = rng.multivariate_normal(MEAN, COV, size=NUM_PARTICLES)
    state.log_pdfs = target.logpdf(state.positions)
    state.log_pdf_grads = target.logpdfgrad(state.positions)
    state.momenta = np.zeros_like(state.positions)
    return state


@pytest.mark.parametrize("selection", ["slice", "multinomial"])
@pytest.mark.parametrize("cls", [UnadjustedNUTSProposal, NUTSProposal])
def test_one_nuts_move_preserves_exact_draws_from_the_target(cls, selection):
    rng = np.random.default_rng(0)
    target = Gaussian()
    state = exact_state(target, rng)

    moved = cls(target, step_size=0.7, selection=selection, rng=rng).propose(state).positions

    variance = np.diag(COV)
    mean_z = (moved.mean(axis=0) - MEAN) / np.sqrt(variance / NUM_PARTICLES)
    variance_z = (moved.var(axis=0) - variance) / (variance * np.sqrt(2 / NUM_PARTICLES))
    assert np.all(np.abs(mean_z) < Z_THRESHOLD), mean_z
    assert np.all(np.abs(variance_z) < Z_THRESHOLD), variance_z


@pytest.mark.parametrize("selection", ["slice", "multinomial"])
def test_jittered_nuts_preserves_exact_draws_from_the_target(selection):
    """Each move's step size is drawn independently of the state, so the jittered move is a
    mixture of pi-invariant NUTS moves and is pi-invariant too."""
    rng = np.random.default_rng(0)
    target = Gaussian()
    state = exact_state(target, rng)
    proposal = NUTSProposal(
        target, step_size=0.7, selection=selection, step_size_jitter=0.9, rng=rng
    )
    moved = proposal.propose(state).positions

    variance = np.diag(COV)
    mean_z = (moved.mean(axis=0) - MEAN) / np.sqrt(variance / NUM_PARTICLES)
    variance_z = (moved.var(axis=0) - variance) / (variance * np.sqrt(2 / NUM_PARTICLES))
    assert np.all(np.abs(mean_z) < Z_THRESHOLD), mean_z
    assert np.all(np.abs(variance_z) < Z_THRESHOLD), variance_z
    assert proposal.last_step_size.min() < 0.1 and proposal.last_step_size.max() > 1.3


def test_multinomial_moves_as_far_as_slice():
    """Staying put is invariant too, so also check that multinomial selection moves the
    particles: its mean squared jump must not be significantly smaller than slice selection's.
    (On this target the two are within noise of each other, at step sizes 0.7 to 1.4.)"""
    target = Gaussian()
    jumps = {}
    for selection in ("slice", "multinomial"):
        rng = np.random.default_rng(0)
        state = exact_state(target, rng)
        start = state.positions.copy()
        proposal = NUTSProposal(target, step_size=0.7, selection=selection, rng=rng)
        moved = proposal.propose(state).positions
        jumps[selection] = np.sum((moved - start) ** 2, axis=1)
    difference = jumps["multinomial"].mean() - jumps["slice"].mean()
    standard_error = np.sqrt((jumps["multinomial"].var() + jumps["slice"].var()) / NUM_PARTICLES)
    assert jumps["slice"].mean() > 0.5
    assert difference > -Z_THRESHOLD * standard_error, difference / standard_error


# --- Unadjusted NUTS (uniform selection) -------------------------------------------------------
#
# Uniform selection is not pi-invariant: it ignores the energy change, so on its own it spreads
# exact draws out (like unadjusted HMC). Its forward L-kernel weight
# pi(x') N(-r') / (pi(x0) N(r0)) is exact instead: from exact draws, the weights average 1 and
# the weighted output is distributed as the target. Slice selection is the opposite.


def forward_weights(target, state):
    """Incremental forward L-kernel weights of the latest move, relative to their mean."""
    log_w = (
        state.log_pdfs
        - state.log_pdfs_old
        - 0.5 * np.sum(state.momenta**2, axis=1)
        + 0.5 * np.sum(state.momenta_old**2, axis=1)
    )
    return np.exp(log_w)


def weighted_variance_z(x, w):
    wn = w / w.sum()
    mean = wn @ x
    variance = np.diag(COV)
    return (wn @ (x - mean) ** 2 - variance) / (variance * np.sqrt(2 / NUM_PARTICLES))


def test_uniform_nuts_forward_weight_is_exact():
    rng = np.random.default_rng(1)
    target = Gaussian()
    state = UnadjustedNUTSProposal(target, step_size=0.7, rng=rng).propose(exact_state(target, rng))
    w = forward_weights(target, state)
    mean_w_z = (w.mean() - 1) / (w.std(ddof=1) / np.sqrt(NUM_PARTICLES))
    assert abs(mean_w_z) < Z_THRESHOLD, (w.mean(), mean_w_z)
    z = weighted_variance_z(state.positions, w)
    assert np.all(np.abs(z) < Z_THRESHOLD), z


def test_uniform_nuts_alone_is_not_pi_invariant():
    """Unweighted, uniform selection inflates the variance of exact draws (it is unadjusted)."""
    rng = np.random.default_rng(2)
    target = Gaussian()
    moved = (
        UnadjustedNUTSProposal(target, step_size=0.7, rng=rng)
        .propose(exact_state(target, rng))
        .positions
    )
    variance = np.diag(COV)
    z = (moved.var(axis=0) - variance) / (variance * np.sqrt(2 / NUM_PARTICLES))
    assert np.all(z > Z_THRESHOLD), z


def test_slice_nuts_forward_weight_counts_the_energy_change_twice():
    """The contrast: slice NUTS is pi-invariant, so its forward weight is biased (E[w] > 1)."""
    rng = np.random.default_rng(3)
    target = Gaussian()
    state = UnadjustedNUTSProposal(target, step_size=0.7, selection="slice", rng=rng).propose(
        exact_state(target, rng)
    )
    w = forward_weights(target, state)
    assert (w.mean() - 1) / (w.std(ddof=1) / np.sqrt(NUM_PARTICLES)) > Z_THRESHOLD
