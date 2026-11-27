"""``SMCState.copy`` returns a snapshot that shares no arrays with the live state."""

import numpy as np

import pysmc
from pysmc.state import SMCState
from pysmc.target.base import TargetBase


class StandardNormal(TargetBase):
    def __init__(self, dim=2):
        self.dim = dim

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum(np.asarray(x) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -phi * x


def filled_state(num_particles=8):
    rng = np.random.default_rng(0)
    state = SMCState(StandardNormal(), num_particles)
    state.update_samples(rng.normal(size=(num_particles, 2)), rng.normal(size=(num_particles, 2)))
    state.update_samples(rng.normal(size=(num_particles, 2)), rng.normal(size=(num_particles, 2)))
    state.update_weights(np.zeros(num_particles), 0.0, np.full(num_particles, 1 / num_particles))
    return state


def test_copy_shares_no_arrays():
    state = filled_state()
    snapshot = state.copy()

    names = ["positions", "momenta", "log_pdfs", "log_weights", "positions_old"]
    names += [k for k, v in vars(state).items() if isinstance(v, np.ndarray)]
    for name in names:
        value = getattr(state, name)
        assert not np.shares_memory(value, getattr(snapshot, name)), name
        assert np.array_equal(value, getattr(snapshot, name)), name


def test_copy_keeps_target_and_executor_shared():
    state = filled_state()
    snapshot = state.copy()
    assert snapshot.target is state.target
    assert snapshot.executor is state.executor


def test_in_place_update_leaves_snapshot_unchanged():
    state = filled_state()
    snapshot = state.copy()
    positions = snapshot.positions.copy()
    log_weights = snapshot.log_weights.copy()

    state.positions += 1.0
    state.log_weights[:] = -5.0

    assert np.array_equal(snapshot.positions, positions)
    assert np.array_equal(snapshot.log_weights, log_weights)


def test_recorded_states_are_independent():
    _, stats = pysmc.SMCSampler(StandardNormal(), seed=0).run(16, 4, record_states=True)
    states = stats.states
    recorded = [s.positions.copy() for s in states]

    states[-1].positions += 100.0

    for s, before in zip(states[:-1], recorded[:-1], strict=True):
        assert np.array_equal(s.positions, before)
