"""The random-walk Metropolis-Hastings ratio includes the proposal correction q(x|x') / q(x'|x)."""

import numpy as np
from scipy.stats import multivariate_normal

from pysmc.proposal.rw import UnadjustedRWProposal
from pysmc.proposal.utils import rw_accept_reject
from pysmc.random import ParticleRandom, Site
from pysmc.state import SMCState

DIM = 2


class StandardNormal:
    dim = DIM

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum(np.asarray(x) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -phi * np.asarray(x)


def moved_state(num_particles=256, seed=0, drift=0.0):
    rng = np.random.default_rng(seed)
    state = SMCState(StandardNormal(), num_particles)
    state.positions_old = rng.normal(size=(num_particles, DIM))
    state.positions = state.positions_old + drift + 0.5 * rng.normal(size=(num_particles, DIM))
    # The accept/reject step uses the stored log densities at both ends
    state.log_pdfs_old = state.target.logpdf(state.positions_old)
    state.log_pdfs = state.target.logpdf(state.positions)
    return state


def test_asymmetric_proposal_correction_enters_the_ratio():
    # Drifted random walk: q(x' | x) = N(x'; x + drift, s^2 I), which is not symmetric.
    drift, scale = np.array([0.4, -0.3]), 0.5
    state = moved_state(drift=drift)
    x, x_new = state.positions_old, state.positions
    q = multivariate_normal(np.zeros(DIM), scale**2 * np.eye(DIM))
    log_q_forward = q.logpdf(x_new - x - drift)
    log_q_reverse = q.logpdf(x - x_new - drift)
    assert not np.allclose(log_q_forward, log_q_reverse)  # the correction is non-zero

    draws = ParticleRandom(1).draws(state.particle_ids)
    accepted = rw_accept_reject(state, log_q_forward, log_q_reverse, draws)

    target = state.target
    log_ratio = target.logpdf(x_new) - target.logpdf(x) + log_q_reverse - log_q_forward
    uniforms = draws.uniform(Site.ACCEPT)
    np.testing.assert_array_equal(accepted, np.log(uniforms) < log_ratio)
    # Dropping the correction would change some decisions, so the test can tell the difference
    without_correction = np.log(uniforms) < target.logpdf(x_new) - target.logpdf(x)
    assert np.any(accepted != without_correction)


def test_random_walk_reverse_density_is_the_density_of_the_reverse_move():
    state = moved_state()
    proposal = UnadjustedRWProposal(state.target, cov=0.3, rng=np.random.default_rng(0))
    q = multivariate_normal(np.zeros(DIM), 0.3 * np.eye(DIM))
    np.testing.assert_allclose(
        proposal.logpdf(state), q.logpdf(state.positions - state.positions_old)
    )
    np.testing.assert_allclose(
        proposal.reverse_logpdf(state), q.logpdf(state.positions_old - state.positions)
    )
