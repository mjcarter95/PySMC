"""NUTS used as an MCMC kernel must leave its target distribution invariant."""

import numpy as np
import pytest
from scipy.stats import multivariate_normal

from pysmc.proposal.nuts import NUTSProposal, NUTSProposalAcceptReject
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


@pytest.mark.parametrize("cls", [NUTSProposal, NUTSProposalAcceptReject])
def test_one_nuts_move_preserves_exact_draws_from_the_target(cls):
    rng = np.random.default_rng(0)
    target = Gaussian()
    state = SMCState(target, NUM_PARTICLES)
    state.positions = rng.multivariate_normal(MEAN, COV, size=NUM_PARTICLES)
    state.log_pdfs = target.logpdf(state.positions)
    state.log_pdf_grads = target.logpdfgrad(state.positions)
    state.momenta = np.zeros_like(state.positions)

    momentum = multivariate_normal(np.zeros(2), np.eye(2))
    moved = cls(target, momentum, step_size=0.7, rng=rng).propose(state).positions

    variance = np.diag(COV)
    mean_z = (moved.mean(axis=0) - MEAN) / np.sqrt(variance / NUM_PARTICLES)
    variance_z = (moved.var(axis=0) - variance) / (variance * np.sqrt(2 / NUM_PARTICLES))
    assert np.all(np.abs(mean_z) < Z_THRESHOLD), mean_z
    assert np.all(np.abs(variance_z) < Z_THRESHOLD), variance_z
