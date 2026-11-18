"""MCMC moves inside a tempered sampler must be invariant for pi_phi at the current temperature."""

import numpy as np
import pytest

from pysmc.proposal.hmc import UnadjustedHMCProposal
from pysmc.proposal.utils import hmc_accept_reject, rw_accept_reject
from pysmc.state import SMCState

DIM = 2
OBSERVATION = np.array([1.5, -0.5])


class TemperedGaussian:
    """pi_phi(x) = N(x; 0, I) * N(y; x, 0.5 I)^phi, so the gradient depends on phi."""

    dim = DIM

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        return -0.5 * np.sum(x**2, axis=-1) - phi * np.sum((OBSERVATION - x) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        x = np.asarray(x)
        return -x + 2 * phi * (OBSERVATION - x)


def state_between_temperatures(num_particles=256, seed=0):
    rng = np.random.default_rng(seed)
    state = SMCState(TemperedGaussian(), num_particles)
    state.phi_old, state.phi = 0.2, 0.6
    state.positions_old = rng.normal(size=(num_particles, DIM))
    state.positions = state.positions_old + 0.5 * rng.normal(size=(num_particles, DIM))
    state.momenta_old = rng.normal(size=(num_particles, DIM))
    state.momenta = rng.normal(size=(num_particles, DIM))
    return state


def kinetic(momenta):
    return 0.5 * np.sum(momenta**2, axis=-1)


@pytest.mark.parametrize("accept_reject", ["rw", "hmc"])
def test_accept_reject_uses_the_current_temperature_at_both_ends(accept_reject):
    state = state_between_temperatures()
    target, phi = state.target, state.phi
    log_ratio = target.logpdf(state.positions, phi=phi) - target.logpdf(
        state.positions_old, phi=phi
    )
    if accept_reject == "rw":
        accepted = rw_accept_reject(state, 0.0, 0.0, rng=np.random.default_rng(1))
    else:
        log_ratio += kinetic(state.momenta_old) - kinetic(state.momenta)
        accepted = hmc_accept_reject(state, rng=np.random.default_rng(1))

    uniforms = np.random.default_rng(1).uniform(size=state.num_particles_local)
    np.testing.assert_array_equal(accepted, np.log(uniforms) < log_ratio)


class FixedMomentum:
    """Momentum 'distribution' that always returns the given momenta."""

    def __init__(self, momenta):
        self.momenta = momenta

    def rvs(self, size, random_state=None):
        return self.momenta.copy()


def test_hmc_trajectory_is_reversible_below_unit_temperature():
    rng = np.random.default_rng(0)
    target = TemperedGaussian()
    state = SMCState(target, 8)
    state.phi = 0.4
    x0 = rng.normal(size=(8, DIM))
    state.positions = x0.copy()
    state.log_pdfs = target.logpdf(x0, phi=state.phi)
    state.log_pdf_grads = target.logpdfgrad(x0, phi=state.phi)

    proposal = UnadjustedHMCProposal(target, 0.2, 10)
    proposal.momentum_proposal = FixedMomentum(rng.normal(size=(8, DIM)))
    state = proposal.propose(state)

    # Flip the final momentum and integrate again: an exact leapfrog trajectory retraces itself.
    proposal.momentum_proposal = FixedMomentum(-state.momenta)
    state = proposal.propose(state)
    np.testing.assert_allclose(state.positions, x0, atol=1e-10)
