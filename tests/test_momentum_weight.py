"""The HMC/NUTS forward-kernel weight uses the starting and final momenta of the same move.

It also checks that the metric M is used consistently: by the dynamics, by the HMC accept/reject
kinetic energy and by the momentum distribution N(0, M).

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
from pysmc.proposal.hmc import HMCProposal, UnadjustedHMCProposal
from pysmc.proposal.nuts import UnadjustedNUTSProposal
from pysmc.proposal.utils import hmc_accept_reject
from pysmc.random import ParticleRandom, Site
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

    def from_normal(self, z):
        draw = self.dist.from_normal(z)
        self.draws.append(np.array(draw, copy=True))
        return draw

    def logpdf(self, x):
        return self.dist.logpdf(x)


def make_proposal(kind, metric):
    rng = np.random.default_rng(0)
    target = Gaussian()
    if kind == "hmc":
        proposal = UnadjustedHMCProposal(target, step_size=0.2, num_steps=5, rng=rng)
    else:
        selection = {"nuts": None, "nuts-slice": "slice", "nuts-multinomial": "multinomial"}[kind]
        proposal = UnadjustedNUTSProposal(target, step_size=0.3, selection=selection, rng=rng)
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


CASES = [
    (kind, metric)
    for kind in ("hmc", "nuts", "nuts-slice", "nuts-multinomial")
    for metric in ("identity", "adapted")
]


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
    proposal = UnadjustedNUTSProposal(Gaussian(), 0.3)
    inv_metric = SCALES**2
    proposal.set_metric(inv_metric)
    np.testing.assert_array_equal(proposal.inv_metric, inv_metric)
    # The momentum distribution must be N(0, M) with M = diag(1 / inv_metric).
    r = np.random.default_rng(0).normal(size=(10, DIM))
    expected = multivariate_normal(np.zeros(DIM), np.diag(1 / inv_metric)).logpdf(r)
    np.testing.assert_allclose(proposal.momentum_proposal.logpdf(r), expected)


def hamiltonian(target, x, r, inv_metric):
    return -target.logpdf(x) + 0.5 * np.einsum("ij,j,ij->i", r, inv_metric, r)


def test_hmc_dynamics_use_the_metric():
    # With a small step, leapfrog conserves the Hamiltonian under the metric it integrates with.
    # Dynamics with a different metric from the momentum distribution would not conserve it.
    proposal = UnadjustedHMCProposal(Gaussian(), 0.01, 50, inv_metric=SCALES**2)
    state = proposal.propose(initial_state(proposal.target))
    h0 = hamiltonian(proposal.target, state.positions_old, state.momenta_old, SCALES**2)
    h1 = hamiltonian(proposal.target, state.positions, state.momenta, SCALES**2)
    np.testing.assert_allclose(h1, h0, atol=1e-3)


def test_hmc_accept_reject_uses_the_metric():
    target = Gaussian()
    rng = np.random.default_rng(2)
    state = initial_state(target)
    state.positions_old = state.positions
    state.momenta_old = rng.normal(size=state.positions.shape) / SCALES
    state.positions = state.positions_old + 0.1 * rng.normal(size=state.positions.shape)
    state.momenta = state.momenta_old + 0.5 * rng.normal(size=state.positions.shape)
    # The accept/reject step uses the stored log densities at both ends
    state.log_pdfs_old = target.logpdf(state.positions_old)
    state.log_pdfs = target.logpdf(state.positions)

    inv_metric = SCALES**2
    log_ratio = hamiltonian(target, state.positions_old, state.momenta_old, inv_metric) - (
        hamiltonian(target, state.positions, state.momenta, inv_metric)
    )
    draws = ParticleRandom(3).draws(state.particle_ids)
    u = draws.uniform(Site.ACCEPT)
    expected = u < np.minimum(1.0, np.exp(log_ratio))
    assert 0 < expected.sum() < expected.size  # the test needs both outcomes

    accepted = hmc_accept_reject(state, draws, inv_metric=inv_metric)
    np.testing.assert_array_equal(accepted, expected)


def test_hmc_proposal_passes_its_metric_to_accept_reject(monkeypatch):
    seen = {}

    def spy(smc_state, draws, inv_metric=None, return_probability=False):
        seen["inv_metric"] = inv_metric
        accepted = np.ones(smc_state.num_particles_local, dtype=bool)
        return (accepted, accepted.astype(float)) if return_probability else accepted

    monkeypatch.setattr("pysmc.proposal.hmc.hmc_accept_reject", spy)
    proposal = HMCProposal(Gaussian(), 0.2, 5, inv_metric=SCALES**2)
    proposal.propose(initial_state(proposal.target))
    np.testing.assert_array_equal(seen["inv_metric"], SCALES**2)


def assert_momentum_is_paired(proposal, inv_metric):
    momentum = proposal.momentum_proposal
    np.testing.assert_allclose(proposal.inv_metric, inv_metric)
    np.testing.assert_allclose(momentum.variance, 1 / inv_metric)
    # The momentum precision and the leapfrog integrator's M^-1 are the proposal's M^-1
    np.testing.assert_array_equal(momentum.precision, proposal.inv_metric)
    np.testing.assert_array_equal(proposal.integrator.inv_metric, proposal.inv_metric)


@pytest.mark.parametrize("cls", [UnadjustedHMCProposal, HMCProposal])
def test_hmc_set_metric_keeps_momentum_and_integrator_paired(cls):
    proposal = cls(Gaussian(), 0.2, 5)
    proposal.set_metric(SCALES**2)
    assert_momentum_is_paired(proposal, SCALES**2)


MAKERS = [
    pytest.param(lambda **kw: UnadjustedHMCProposal(Gaussian(), 0.2, 5, **kw), id="unadjusted-hmc"),
    pytest.param(lambda **kw: HMCProposal(Gaussian(), 0.2, 5, **kw), id="hmc"),
    pytest.param(lambda **kw: UnadjustedNUTSProposal(Gaussian(), 0.3, **kw), id="nuts"),
]


@pytest.mark.parametrize("make", MAKERS)
def test_constructor_metric_defaults_to_identity(make):
    assert_momentum_is_paired(make(), np.ones(DIM))


@pytest.mark.parametrize("make", MAKERS)
def test_constructor_sets_the_metric(make):
    assert_momentum_is_paired(make(inv_metric=SCALES**2), SCALES**2)


@pytest.mark.parametrize("make", MAKERS)
@pytest.mark.parametrize(
    "inv_metric",
    [np.ones(DIM + 1), np.eye(DIM), np.array([1.0, 0.0, 1.0]), np.array([1.0, -1.0, 1.0])],
    ids=["wrong-length", "matrix", "zero", "negative"],
)
def test_invalid_metric_is_rejected(make, inv_metric):
    with pytest.raises(ValueError, match="inv_metric"):
        make(inv_metric=inv_metric)
