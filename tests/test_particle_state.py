"""Per-particle attributes: register one once; resampling, copying and MPI then follow."""

import numpy as np
import pytest

import pysmc
from pysmc.importance_sampling import normalise_weights
from pysmc.resampling.base import pack, unpack
from pysmc.resampling.systematic import SystematicResampling
from pysmc.state import Particle, ParticleAttribute, SMCState

DIM, N = 3, 32


class Normal:
    dim = DIM

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum(np.asarray(x) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -phi * np.asarray(x)


def weighted_state(seed=0):
    rng = np.random.default_rng(seed)
    state = SMCState(Normal(), N)
    state.update_samples(rng.normal(size=(N, DIM)), rng.normal(size=(N, DIM)))
    state.log_weights = 2.0 * rng.normal(size=N)
    state.normalised_weights, state.log_normalising_constant = normalise_weights(state.log_weights)
    return state


def test_core_attributes_are_registered_with_their_roles():
    attributes = SMCState(Normal(), N).attributes
    assert list(attributes) == [
        "position",
        "momentum",
        "log_pdf",
        "grad",
        "log_weight",
        "normalised_weight",
    ]
    assert attributes["position"].shape == (DIM,) and attributes["position"].kind == "core"
    assert attributes["momentum"].kind == "auxiliary"
    assert attributes["log_pdf"].kind == "cache" and attributes["grad"].kind == "cache"
    assert not attributes["log_weight"].resample and not attributes["normalised_weight"].resample


def test_original_property_names_are_the_attributes():
    state = weighted_state()
    assert state.positions is state["position"]
    assert state.log_pdfs is state["log_pdf"]
    assert state.log_pdf_grads is state["grad"]
    assert state.positions_old is state.old["position"]
    assert state.normalised_weights_old is state.old["normalised_weight"]
    state.positions = np.zeros((N, DIM))
    np.testing.assert_array_equal(state["position"], 0.0)


def test_update_samples_keeps_old_values():
    state = weighted_state()
    before = state["position"]
    state.update_samples(before + 1.0, state.momenta)
    assert state.old["position"] is before
    np.testing.assert_array_equal(state.positions, before + 1.0)
    np.testing.assert_array_equal(state.log_pdfs, Normal().logpdf(before + 1.0))


def test_register_fills_and_validates():
    state = SMCState(Normal(), N)
    state.register(ParticleAttribute("step_size", kind="inherited"), 0.25)
    np.testing.assert_array_equal(state["step_size"], np.full(N, 0.25))
    state.register(ParticleAttribute("count", dtype=np.int64))
    assert state["count"].dtype == np.int64 and np.all(state["count"] == 0)
    assert np.all(np.isnan(state.register(ParticleAttribute("h", (DIM,))).empty(2)))

    # The same definition again is a no-op that may set the value; a different one is an error.
    state.register(ParticleAttribute("step_size", kind="inherited"), 0.5)
    np.testing.assert_array_equal(state["step_size"], 0.5)
    with pytest.raises(ValueError, match="already registered"):
        state.register(ParticleAttribute("step_size", kind="cache"))


def test_set_checks_shape_and_dtype():
    state = SMCState(Normal(), N)
    with pytest.raises(ValueError, match="shape"):
        state["position"] = np.zeros((N, DIM + 1))
    with pytest.raises(KeyError, match="register"):
        state["unknown"] = np.zeros(N)
    state.register(ParticleAttribute("count", dtype=np.int64))
    with pytest.raises(TypeError, match="cannot store"):
        state["count"] = np.full(N, 0.5)
    state["log_pdf"] = np.arange(N)  # integers are stored as floats
    assert state["log_pdf"].dtype == np.float64


@pytest.mark.parametrize("bad", [dict(kind="other"), dict(name="")])
def test_attribute_rejects_bad_definitions(bad):
    with pytest.raises(ValueError):
        ParticleAttribute(**{"name": "x", **bad})


def test_particle_view_is_read_only():
    state = weighted_state()
    particle = state[3]
    assert isinstance(particle, Particle)
    assert set(particle) == set(state.attributes)
    np.testing.assert_array_equal(particle["position"], state.positions[3])
    assert particle["log_pdf"] == state.log_pdfs[3]
    with pytest.raises(ValueError):
        particle["position"][0] = 1.0
    np.testing.assert_array_equal(state[-1]["position"], state.positions[-1])
    with pytest.raises(IndexError):
        state[N]


def test_resampling_moves_every_registered_attribute_exactly():
    state = weighted_state()
    big = np.arange(N, dtype=np.int64) + 2**60  # loses bits if cast through float64
    state.register(ParticleAttribute("label", dtype=np.int64), big)
    state.register(ParticleAttribute("flag", dtype=bool), np.arange(N) % 3 == 0)
    state.register(
        ParticleAttribute("hessian", (DIM, DIM)), np.arange(N)[:, None, None] * np.eye(DIM)
    )
    state.register(ParticleAttribute("diagnostic", resample=False), np.arange(N, dtype=float))
    first_coordinate = state.positions[:, 0].copy()

    state, _ = SystematicResampling(rng=np.random.default_rng(1)).resample(state)

    ancestors = np.array([np.flatnonzero(first_coordinate == x)[0] for x in state.positions[:, 0]])
    assert len(np.unique(ancestors)) < N  # it did resample
    np.testing.assert_array_equal(state["label"], big[ancestors])
    np.testing.assert_array_equal(state["flag"], ancestors % 3 == 0)
    np.testing.assert_array_equal(state["hessian"], ancestors[:, None, None] * np.eye(DIM))
    np.testing.assert_array_equal(state["diagnostic"], np.arange(N))  # not moved


def test_copy_copies_registered_attributes_and_old_values():
    state = weighted_state()
    state.register(ParticleAttribute("step_size", kind="inherited"), 0.1)
    snapshot = state.copy()
    state["step_size"][:] = 9.0
    state.old["position"][:] = 9.0
    np.testing.assert_array_equal(snapshot["step_size"], 0.1)
    assert not np.any(snapshot.old["position"] == 9.0)
    # Registering on the snapshot leaves the original alone.
    snapshot.register(ParticleAttribute("extra"))
    assert "extra" in snapshot and "extra" not in state


def test_pack_is_byte_exact_for_any_dtype():
    rng = np.random.default_rng(0)
    floats = rng.normal(size=(5, 2))
    floats[0, 0], floats[1, 1], floats[2, 0] = np.nan, np.inf, -np.inf
    arrays = [
        floats,
        np.arange(5, dtype=np.int64) + 2**62 + 1,
        np.array([True, False, True, True, False]),
        rng.integers(0, 100, size=(5, 3)).astype(np.int32),
        rng.normal(size=(5, 2, 2)).astype(np.float32),
    ]
    matrix = pack(arrays, 5)
    assert matrix.dtype == np.int64
    for original, restored in zip(arrays, unpack(matrix, arrays), strict=True):
        assert restored.dtype == original.dtype and restored.shape == original.shape
        assert original.tobytes() == restored.tobytes()

    # Masking rows by multiplying by 0/1 and adding, as the distributed redistribution does,
    # keeps the bits.
    mask = np.array([1, 0, 1, 1, 0])[:, None]
    moved = matrix * mask + matrix[::-1] * (1 - mask)
    expected = np.where(mask.astype(bool), matrix, matrix[::-1])
    for a, b in zip(unpack(moved, arrays), unpack(expected, arrays), strict=True):
        assert a.tobytes() == b.tobytes()


# --- Snapshots: SMCState.copy shares no arrays with the live state -------------------------------


def test_copy_shares_no_arrays():
    state = weighted_state()
    snapshot = state.copy()

    names = ["positions", "momenta", "log_pdfs", "log_weights", "positions_old"]
    names += [k for k, v in vars(state).items() if isinstance(v, np.ndarray)]
    for name in names:
        value = getattr(state, name)
        assert not np.shares_memory(value, getattr(snapshot, name)), name
        assert np.array_equal(value, getattr(snapshot, name), equal_nan=True), name


def test_copy_keeps_target_and_executor_shared():
    state = weighted_state()
    snapshot = state.copy()
    assert snapshot.target is state.target
    assert snapshot.executor is state.executor


def test_in_place_update_leaves_snapshot_unchanged():
    state = weighted_state()
    snapshot = state.copy()
    positions = snapshot.positions.copy()
    log_weights = snapshot.log_weights.copy()

    state.positions += 1.0
    state.log_weights[:] = -5.0

    assert np.array_equal(snapshot.positions, positions)
    assert np.array_equal(snapshot.log_weights, log_weights)


def test_recorded_states_are_independent():
    _, stats = pysmc.SMCSampler(Normal(), seed=0).run(16, 4, record_states=True)
    states = stats.states
    recorded = [s.positions.copy() for s in states]

    states[-1].positions += 100.0

    for s, before in zip(states[:-1], recorded[:-1], strict=True):
        assert np.array_equal(s.positions, before)
