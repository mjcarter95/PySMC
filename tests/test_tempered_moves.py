"""MCMC moves inside a tempered sampler must be invariant for pi_phi at the current temperature."""

import numpy as np
import pytest

from pysmc import MCMCSampler, TemperedSMCSampler
from pysmc.proposal.hmc import UnadjustedHMCProposal
from pysmc.proposal.utils import hmc_accept_reject, rw_accept_reject
from pysmc.random import ParticleRandom, Site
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
    """A state after a move at phi = 0.6, holding log pi_phi at both ends of the move."""
    rng = np.random.default_rng(seed)
    target = TemperedGaussian()
    state = SMCState(target, num_particles)
    state.phi_old, state.phi = 0.2, 0.6
    state.positions_old = rng.normal(size=(num_particles, DIM))
    state.positions = state.positions_old + 0.5 * rng.normal(size=(num_particles, DIM))
    state.momenta_old = rng.normal(size=(num_particles, DIM))
    state.momenta = rng.normal(size=(num_particles, DIM))
    state.log_pdfs_old = target.logpdf(state.positions_old, phi=state.phi)
    state.log_pdfs = target.logpdf(state.positions, phi=state.phi)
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
    draws = ParticleRandom(1).draws(state.particle_ids)
    if accept_reject == "rw":
        accepted = rw_accept_reject(state, 0.0, 0.0, draws)
    else:
        log_ratio += kinetic(state.momenta_old) - kinetic(state.momenta)
        accepted = hmc_accept_reject(state, draws)

    uniforms = draws.uniform(Site.ACCEPT)
    np.testing.assert_array_equal(accepted, np.log(uniforms) < log_ratio)


def spy_on_accept_reject(monkeypatch, module, name):
    """Record, at every call, whether the state's stored log densities at both ends of the move
    are those of pi_phi at the state's current temperature."""
    original = getattr(module, name)
    checks = []

    def spy(smc_state, *args, **kwargs):
        target, phi = smc_state.target, smc_state.phi
        for positions, stored in (
            (smc_state.positions, smc_state.log_pdfs),
            (smc_state.positions_old, smc_state.log_pdfs_old),
        ):
            checks.append(np.allclose(stored, target.logpdf(positions, phi=phi), rtol=1e-12))
        return original(smc_state, *args, **kwargs)

    monkeypatch.setattr(module, name, spy)
    return checks


@pytest.mark.parametrize("proposal", ["rw", "hmc"])
@pytest.mark.parametrize("tempering_scheme", ["linear", "adaptive"])
def test_tempered_sampler_keeps_stored_log_densities_at_the_current_temperature(
    monkeypatch, proposal, tempering_scheme
):
    """The accept/reject steps use the stored log densities, so the tempered sampler must hold
    them at the temperature of the move, after reweighting and resampling."""
    import pysmc.proposal.hmc as hmc_module
    import pysmc.proposal.rw as rw_module

    module, name = (
        (rw_module, "rw_accept_reject")
        if proposal == "rw"
        else (
            hmc_module,
            "hmc_accept_reject",
        )
    )
    checks = spy_on_accept_reject(monkeypatch, module, name)
    sampler = TemperedSMCSampler(
        TemperedGaussian(), proposal, tempering_scheme=tempering_scheme, seed=0
    )
    sampler.run(64, 8)
    assert checks and all(checks)


@pytest.mark.parametrize("proposal", ["rw", "hmc"])
def test_mcmc_sampler_keeps_stored_log_densities_at_the_target(monkeypatch, proposal):
    import pysmc.proposal.hmc as hmc_module
    import pysmc.proposal.rw as rw_module

    module, name = (
        (rw_module, "rw_accept_reject")
        if proposal == "rw"
        else (
            hmc_module,
            "hmc_accept_reject",
        )
    )
    checks = spy_on_accept_reject(monkeypatch, module, name)
    MCMCSampler(TemperedGaussian(), proposal, seed=0).run(64, 6)
    assert checks and all(checks)


class FixedMomentum:
    """Momentum 'distribution' that always returns the given momenta."""

    def __init__(self, momenta):
        self.momenta = momenta

    def from_normal(self, z):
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
