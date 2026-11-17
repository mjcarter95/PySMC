import numpy as np

from pysmc.executor.sequential import SequentialExecutor
from pysmc.proposal.rw import RWProposal, RWProposalAcceptReject
from pysmc.state import SMCState


class StandardNormal:
    dim = 2

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum(np.asarray(x) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -phi * np.asarray(x)


class TwoProcessExecutor(SequentialExecutor):
    """Pretends to be one of two MPI ranks, so each holds half the particles."""

    def __init__(self):
        super().__init__()
        self.num_procs = 2


def test_rw_proposes_one_move_per_local_particle():
    target = StandardNormal()
    state = SMCState(target, 8, TwoProcessExecutor())
    rng = np.random.default_rng(0)
    state.positions = rng.standard_normal((state.num_particles_local, target.dim))
    state.log_pdfs = target.logpdf(state.positions)
    state.positions_old = state.positions.copy()
    state.log_pdfs_old = state.log_pdfs.copy()

    for proposal in (RWProposal(target, rng=rng), RWProposalAcceptReject(target, rng=rng)):
        proposed = proposal.propose(state)
        assert proposed.positions.shape == (4, 2)
