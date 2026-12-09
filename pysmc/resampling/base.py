from abc import ABC, abstractmethod

import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor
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
    """Resamples the particles, together with any other per-particle arrays.

    Resampling replaces each particle by a copy of an ancestor chosen in proportion to the
    weights. Everything that belongs to a particle moves with it: its position, momentum, log
    density and gradient, and any extra per-particle arrays passed to :meth:`resample`, such as
    the per-particle step sizes tuned during the adaptive sampler's warm-up. The log densities
    travel with the particles, so the target is not evaluated again.

    Subclasses choose the ancestors and move the arrays, in :meth:`_move`.

    Args:
        resampling_threshold: Fraction of the number of particles below which the ESS triggers
            resampling in :meth:`resample_if_required`. The two ends are switches: 0 never
            resamples and 1 resamples at every call, even when the ESS is N.
        executor: Executor the sampler runs on. Defaults to a single process.
        rng: Random number generator for the ancestor draws.
    """

    def __init__(self, resampling_threshold=0.5, executor=None, rng=None):
        if not 0.0 <= resampling_threshold <= 1.0:
            raise ValueError(
                f"resampling_threshold must be in [0, 1], got {resampling_threshold}; it is the "
                "fraction of the particle count below which the ESS triggers resampling."
            )
        if executor is None:
            executor = SequentialExecutor()
        if rng is None:
            rng = np.random.default_rng()
        self.resampling_threshold = resampling_threshold
        self.executor = executor
        self.rng = rng

    def resample_if_required(self, smc_state, *arrays) -> tuple[SMCState, tuple]:
        """Resample if the ESS is below ``resampling_threshold`` times the number of particles.

        A threshold of 0 never resamples and a threshold of 1 always does: the ESS can't be
        below 0, and it can equal N (equal weights), where ``ESS < N`` would not resample.
        Sets ``smc_state.resampled`` to whether it resampled.

        Args:
            smc_state: State to resample.
            *arrays: Extra per-particle arrays, each with this process's particles along the
                first axis, to move with the particles.

        Returns:
            ``(smc_state, arrays)``: the state, and the extra arrays (resampled or not) as a
            tuple in the order given.
        """
        if self.resampling_threshold <= 0.0:
            resample = False
        elif self.resampling_threshold >= 1.0:
            resample = True
        else:
            resample = smc_state.ess < self.resampling_threshold * smc_state.num_particles
        if resample:
            smc_state, arrays = self.resample(smc_state, *arrays)
        smc_state.resampled = bool(resample)

        return smc_state, tuple(arrays)

    def resample(self, smc_state, *arrays) -> tuple[SMCState, tuple]:
        """Resample unconditionally; see :meth:`resample_if_required`.

        Moves the positions, momenta, log densities and gradients of the state, and the extra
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
        fields = [
            smc_state.positions,
            smc_state.momenta,
            smc_state.log_pdfs,
            smc_state.log_pdf_grads,
            *arrays,
        ]
        moved = self._move(smc_state, [np.asarray(f) for f in fields])
        (
            smc_state.positions,
            smc_state.momenta,
            smc_state.log_pdfs,
            smc_state.log_pdf_grads,
        ) = moved[:4]
        smc_state = reset_weights_after_resampling(smc_state)

        return smc_state, tuple(moved[4:])

    @abstractmethod
    def _move(self, smc_state, fields: list) -> list:
        """Choose ancestors from ``smc_state.normalised_weights`` and move every array to them.

        Each array has this process's particles along its first axis, and the result has the
        same shapes. Under MPI, particles may move between processes.
        """


def pack(fields, num_rows):
    """Stack per-particle arrays into one (num_rows, k) float matrix, so they move together."""
    return np.column_stack([np.reshape(f, (num_rows, -1)).astype(float) for f in fields])


def unpack(matrix, like):
    """Split a matrix from :func:`pack` back into arrays shaped and typed like ``like``."""
    out, start = [], 0
    for f in like:
        width = int(np.prod(f.shape[1:], dtype=int))
        block = matrix[:, start : start + width]
        out.append(np.reshape(block, (matrix.shape[0], *f.shape[1:])).astype(f.dtype))
        start += width
    return out
