"""The HMC/NUTS forward-kernel weight uses the starting and final momenta of the same move.

The incremental weight with the forward L-kernel is

    log pi(x') - log pi(x0) + log N(-r'; 0, M) - log N(r0; 0, M),

where r0 is the momentum drawn at the start of the move and r' the momentum at its end. These
tests recompute it by hand and check the momentum and metric conventions it relies on.
"""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from pysmc.importance_sampling import normalise_weights
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.proposal.hmc import UnadjustedHMCProposal
from pysmc.proposal.nuts import UnadjustedNUTSProposal
from pysmc.state import SMCState
from pysmc.weight_updater import WeightUpdater

DIM = 3
MEAN = np.array([1.0, -0.5, 0.8])
SCALES = np.array([0.3, 1.0, 2.0])  # very different scales, so a non-identity metric matters


class Gaussian:
    dim = DIM

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum(((np.asarray(x) - MEAN) / SCALES) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -phi * (np.asarray(x) - MEAN) / SCALES**2


class RecordingMomentum:
    """Wraps a momentum distribution and records every draw."""

    def __init__(self, dist):
        self.dist = dist
        self.draws = []

    def rvs(self, size, random_state=None):
        draw = self.dist.rvs(size, random_state=random_state)
        self.draws.append(np.array(draw, copy=True))
        return draw

    def logpdf(self, x):
        return self.dist.logpdf(x)


def make_proposal(kind, metric):
    rng = np.random.default_rng(0)
    target = Gaussian()
    identity = multivariate_normal(np.zeros(DIM), np.eye(DIM))
    if kind == "hmc":
        proposal = UnadjustedHMCProposal(target, identity, step_size=0.2, num_steps=5, rng=rng)
    else:
        proposal = UnadjustedNUTSProposal(target, identity, step_size=0.3, rng=rng)
        if metric == "adapted":
            proposal.set_metric(SCALES**2)
    proposal.momentum_proposal = RecordingMomentum(proposal.momentum_proposal)
    return proposal


def initial_state(target, num_particles=16):
    rng = np.random.default_rng(1)
    state = SMCState(target, num_particles)
    state.positions = MEAN + SCALES * rng.normal(size=(num_particles, DIM))
    state.momenta = np.zeros_like(state.positions)
    state.log_pdfs = target.logpdf(state.positions)
    state.log_pdf_grads = target.logpdfgrad(state.positions)
    state.log_weights = np.full(num_particles, -np.log(num_particles))
    state.normalised_weights, state.log_normalising_constant = normalise_weights(state.log_weights)
    return state


CASES = [("hmc", "identity"), ("nuts", "identity"), ("nuts", "adapted")]


@pytest.mark.parametrize(("kind", "metric"), CASES)
def test_momenta_old_is_the_starting_draw(kind, metric):
    proposal = make_proposal(kind, metric)
    state = proposal.propose(initial_state(proposal.target))
    (r0,) = proposal.momentum_proposal.draws
    np.testing.assert_array_equal(state.momenta_old, r0)
    assert not np.allclose(state.momenta, r0)


@pytest.mark.parametrize(("kind", "metric"), CASES)
def test_forward_kernel_weight_matches_hand_derivation(kind, metric):
    proposal = make_proposal(kind, metric)
    target, momentum = proposal.target, proposal.momentum_proposal
    state = initial_state(target)
    x0, log_w0 = state.positions.copy(), state.log_weights.copy()

    state = proposal.propose(state)
    (r0,) = momentum.draws
    x1, r1 = state.positions, state.momenta
    expected = (
        log_w0 + target.logpdf(x1) - target.logpdf(x0) + momentum.logpdf(-r1) - momentum.logpdf(r0)
    )

    state = WeightUpdater(target, proposal, ForwardLKernel(proposal)).update(state)
    np.testing.assert_allclose(state.log_weights, expected, rtol=1e-12, atol=1e-12)


def test_set_metric_updates_the_momentum_distribution_to_match():
    proposal = UnadjustedNUTSProposal(
        Gaussian(), multivariate_normal(np.zeros(DIM), np.eye(DIM)), 0.3
    )
    inv_metric = SCALES**2
    proposal.set_metric(inv_metric)
    np.testing.assert_array_equal(proposal.inv_metric, inv_metric)
    # The momentum distribution must be N(0, M) with M = diag(1 / inv_metric).
    r = np.random.default_rng(0).normal(size=(10, DIM))
    expected = multivariate_normal(np.zeros(DIM), np.diag(1 / inv_metric)).logpdf(r)
    np.testing.assert_allclose(proposal.momentum_proposal.logpdf(r), expected)
