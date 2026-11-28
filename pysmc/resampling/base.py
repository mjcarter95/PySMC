from abc import ABC, abstractmethod

import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor
from pysmc.random import as_particle_random
from pysmc.state import SMCState


def reset_weights_after_resampling(smc_state) -> SMCState:
    """Give every particle weight 1/N after resampling, keeping the normalising-constant estimate.

    The stored log weights follow the convention ``logsumexp(log_weights) = log Z_hat``. After
    resampling each particle carries an equal share of Z_hat, so
    ``log_weights = log Z_hat - log N``, and later incremental weights keep accumulating the
    estimate.
    """
    smc_state.log_weights = np.full(
        smc_state.num_particles_local,
        smc_state.log_normalising_constant - np.log(smc_state.num_particles),
    )
    smc_state.normalised_weights = np.full(
        smc_state.num_particles_local, 1 / smc_state.num_particles
    )
    return smc_state


class ResamplingBase(ABC):
    """Resamples the particles, together with every per-particle attribute of the state.

    Resampling replaces each particle by a copy of an ancestor chosen in proportion to the
    weights. Everything that belongs to a particle moves with it: every attribute of the state
    registered with ``resample=True`` (position, momentum, log density, gradient, and any attribute
    a component registered, such as the per-particle step sizes tuned during the adaptive
    sampler's warm-up). The log densities travel with the particles, so the target is not
    evaluated again. Extra per-particle arrays that are not state attributes can also be passed to
    :meth:`resample`.

    Subclasses choose the ancestors and move the arrays, in :meth:`_move`.

    Args:
        resampling_threshold: Fraction of the number of particles below which the ESS triggers
            resampling in :meth:`resample_if_required`.
        executor: Executor the sampler runs on. Defaults to a single process.
        rng: Keyed random numbers for the ancestor draws: a
            :class:`~pysmc.random.ParticleRandom`, or a seed or Generator for one.
    """

    def __init__(self, resampling_threshold=0.5, executor=None, rng=None):
        if not 0.0 <= resampling_threshold <= 1.0:
            raise ValueError(
                f"resampling_threshold must be in [0, 1], got {resampling_threshold}; it is the "
                "fraction of the particle count below which the ESS triggers resampling."
            )
        if executor is None:
            executor = SequentialExecutor()
        self.resampling_threshold = resampling_threshold
        self.executor = executor
        self.rng = as_particle_random(rng)

    def resample_if_required(self, smc_state, *arrays) -> tuple[SMCState, tuple]:
        """Resample if the ESS is below ``resampling_threshold`` times the number of particles.

        Sets ``smc_state.resampled`` to whether it resampled.

        Args:
            smc_state: State to resample.
            *arrays: Extra per-particle arrays, each with this process's particles along the
                first axis, to move with the particles.

        Returns:
            ``(smc_state, arrays)``: the state, and the extra arrays (resampled or not) as a
            tuple in the order given.
        """
        resample = smc_state.ess < self.resampling_threshold * smc_state.num_particles
        if resample:
            smc_state, arrays = self.resample(smc_state, *arrays)
        smc_state.resampled = bool(resample)

        return smc_state, tuple(arrays)

    def resample(self, smc_state, *arrays) -> tuple[SMCState, tuple]:
        """Resample unconditionally; see :meth:`resample_if_required`.

        Moves every attribute of the state registered with ``resample=True``, and the extra
        ``arrays``, to the chosen ancestors, then gives every particle weight 1/N while keeping
        the normalising-constant estimate. Does not change ``smc_state.resampled``.
        """
        n_local = smc_state.num_particles_local
        for i, array in enumerate(arrays):
            if np.shape(array)[:1] != (n_local,):
                raise ValueError(
                    f"Per-particle array {i} has shape {np.shape(array)}; its first axis must be "
                    f"this process's {n_local} particles."
                )
        names = smc_state.resampled_attributes()
        moving = [smc_state[name] for name in names] + [np.asarray(a) for a in arrays]
        moved = self._move(smc_state, moving)
        for name, value in zip(names, moved, strict=False):
            smc_state[name] = value
        smc_state = reset_weights_after_resampling(smc_state)

        return smc_state, tuple(moved[len(names) :])

    @abstractmethod
    def _move(self, smc_state, arrays: list) -> list:
        """Choose ancestors from ``smc_state.normalised_weights`` and move every array to them.

        Each array has this process's particles along its first axis, and the result has the
        same shapes. Under MPI, particles may move between processes.
        """


# Signed, so that the redistribution's masking (multiplying by int64 or bool arrays, then adding)
# keeps the words integer; uint64 times int64 would promote to float64 and lose bits.
_WORD = np.dtype(np.int64)


def _row_bytes(f, num_rows):
    """View one per-particle array as (num_rows, nbytes) raw bytes, padded to whole words."""
    f = np.ascontiguousarray(f)
    raw = f.reshape(num_rows, -1).view(np.uint8).reshape(num_rows, -1)
    pad = -raw.shape[1] % _WORD.itemsize
    if pad:
        raw = np.hstack([raw, np.zeros((num_rows, pad), dtype=np.uint8)])
    return raw


def pack(arrays, num_rows):
    """Stack per-particle arrays into one (num_rows, k) ``int64`` matrix, so they move together.

    Each array's rows are copied as raw bytes (padded to whole 8-byte words), not cast, so every
    dtype round-trips exactly: integers above 2**53, booleans, and NaN or infinite floats.
    Anything that moves the rows of the matrix (indexing, MPI send and receive, masking by
    multiplying by 0 or 1 and adding) moves the arrays bit for bit.
    """
    blocks = [_row_bytes(f, num_rows) for f in arrays]
    if not blocks:
        return np.empty((num_rows, 0), dtype=_WORD)
    return np.ascontiguousarray(np.hstack(blocks)).view(_WORD)


def unpack(matrix, like):
    """Split a matrix from :func:`pack` back into arrays shaped and typed like ``like``."""
    num_rows = matrix.shape[0]
    raw = np.ascontiguousarray(matrix, dtype=_WORD).view(np.uint8).reshape(num_rows, -1)
    out, start = [], 0
    for f in like:
        f = np.asarray(f)
        width = int(np.prod(f.shape[1:], dtype=int)) * f.dtype.itemsize
        block = np.ascontiguousarray(raw[:, start : start + width])
        out.append(block.view(f.dtype).reshape(num_rows, *f.shape[1:]))
        start += width + (-width % _WORD.itemsize)
    return out
