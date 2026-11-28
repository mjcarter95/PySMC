"""Moves draw by global particle id, so splitting the particles across processes changes nothing.

Each "process" here is a state for one rank's block of particles (a fake executor reports the
rank), so the check runs without MPI. tests/test_mpi.py runs the samplers under mpirun.
"""

import numpy as np
import pytest

from pysmc.adaption.ft import FTTuning
from pysmc.executor.sequential import SequentialExecutor
from pysmc.proposal import (
    HMCProposal,
    NUTSProposal,
    RWProposal,
    UnadjustedHMCProposal,
    UnadjustedNUTSProposal,
    UnadjustedRWProposal,
)
from pysmc.random import ParticleRandom
from pysmc.state import SMCState

DIM, N = 3, 16


class Banana:
    dim = DIM

    def logpdf(self, x, phi=1.0):
        x = np.asarray(x)
        return -0.5 * (x[:, 0] ** 2 + (x[:, 1] - x[:, 0] ** 2) ** 2 + x[:, 2] ** 2)

    def logpdfgrad(self, x, phi=1.0):
        x = np.asarray(x)
        d = x[:, 1] - x[:, 0] ** 2
        return np.column_stack([-x[:, 0] + 2 * x[:, 0] * d, -d, -x[:, 2]])


class FakeRank(SequentialExecutor):
    def __init__(self, rank, num_procs):
        super().__init__()
        self.rank, self.num_procs = rank, num_procs


PROPOSALS = {
    "rw": lambda rng: UnadjustedRWProposal(Banana(), 0.5, rng=rng),
    "rw-ar": lambda rng: RWProposal(Banana(), 0.5, rng=rng),
    "hmc-jitter": lambda rng: UnadjustedHMCProposal(
        Banana(), 0.3, 6, step_size_jitter=0.2, num_steps_jitter=0.5, rng=rng
    ),
    "hmc-ar": lambda rng: HMCProposal(Banana(), 0.3, 6, rng=rng),
    "nuts-uniform": lambda rng: UnadjustedNUTSProposal(Banana(), 0.3, rng=rng),
    "nuts-slice": lambda rng: NUTSProposal(Banana(), 0.3, rng=rng),
    "nuts-multinomial": lambda rng: NUTSProposal(Banana(), 0.3, selection="multinomial", rng=rng),
}


def state_for(rank, num_procs):
    x = np.random.default_rng(0).normal(size=(N, DIM))
    state = SMCState(Banana(), N, FakeRank(rank, num_procs))
    rows = slice(rank * N // num_procs, (rank + 1) * N // num_procs)
    target = state.target
    state.positions = x[rows]
    state.log_pdfs = target.logpdf(x[rows])
    state.log_pdf_grads = target.logpdfgrad(x[rows])
    state.normalised_weights = np.full(N // num_procs, 1 / N)
    return state


@pytest.mark.parametrize("name", PROPOSALS)
@pytest.mark.parametrize("num_procs", [2, 4])
def test_moves_do_not_depend_on_the_split(name, num_procs):
    def run(rank, procs):
        proposal = PROPOSALS[name](ParticleRandom(5))
        state = state_for(rank, procs)
        for _ in range(3):
            state = proposal.propose(state)
        return state

    whole = run(0, 1)
    parts = [run(rank, num_procs) for rank in range(num_procs)]
    for name in ("positions", "momenta", "log_pdfs", "acceptance_rate"):
        expected = getattr(whole, name)
        np.testing.assert_array_equal(np.concatenate([getattr(p, name) for p in parts]), expected)


def test_ft_tuning_does_not_depend_on_the_split():
    def tuned(rank, procs):
        tuning = FTTuning("hmc", DIM, rng=ParticleRandom(2))
        kernel = UnadjustedHMCProposal(Banana(), 0.1, 3, rng=ParticleRandom(3))
        tuning.tune(state_for(rank, procs), kernel)
        return np.asarray(kernel.step_size), np.asarray(kernel.num_steps)

    step, num_steps = tuned(0, 1)
    parts = [tuned(rank, 2) for rank in range(2)]
    np.testing.assert_array_equal(np.concatenate([p[0] for p in parts]), step)
    np.testing.assert_array_equal(np.concatenate([p[1] for p in parts]), num_steps)


def test_every_move_is_a_new_draw_event():
    rng = ParticleRandom(0)
    proposal = RWProposal(Banana(), 0.5, rng=rng)
    state = proposal.propose(state_for(0, 1))
    first = state.positions - state.positions_old
    state = proposal.propose(state)
    assert rng.event == 1
    assert not np.allclose(first, state.positions - state.positions_old)
