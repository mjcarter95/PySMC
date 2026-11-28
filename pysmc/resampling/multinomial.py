import warnings

import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor
from pysmc.random import Site
from pysmc.resampling.base import ResamplingBase, pack, unpack

try:
    from smccomponents.resample.mpi.ncopies import check_stability, get_ncopies
    from smccomponents.resample.mpi.redistribution import fixed_size_redistribution

    smccomponents_available = True
except ImportError:
    warnings.warn(
        "SMCComponents is not installed. Resampling will occur centrally when sampling in "
        "parallel.\nVisit https://github.com/UoL-SignalProcessingGroup/SMCComponents for "
        "installation instructions",
        stacklevel=2,
    )
    smccomponents_available = False


class MultinomialResampling(ResamplingBase):
    """Multinomial resampling: N ancestors drawn independently in proportion to the weights.

    Slot j's ancestor is drawn by the inverse CDF of the weights at a uniform keyed by j (see
    :mod:`pysmc.random`). Under MPI, with SMCComponents
    installed, the number of copies of each particle is drawn in parallel and the particles are
    redistributed between processes (Varsi et al.); without it, the particles are gathered to
    rank 0, resampled there and scattered back. Under MPI all the per-particle arrays are stacked
    into one matrix, so they are redistributed (or gathered and scattered) once.
    """

    def _move(self, smc_state, arrays):
        # Every process moves to the next draw event, whichever path it takes
        k = self.rng.advance()
        if isinstance(self.executor, SequentialExecutor):
            return self._move_sequential(smc_state, arrays, k)
        if smccomponents_available:
            return self._move_distributed(smc_state, arrays, k)
        return self._move_gathered(smc_state, arrays, k)

    def _draw_ancestors(self, weights, k):
        """Ancestor of every slot j: the inverse CDF of ``weights`` at slot j's uniform."""
        cdf = np.cumsum(weights)
        u = self.rng.uniform(np.arange(len(weights)), k, Site.RESAMPLE) * cdf[-1]
        return np.minimum(np.searchsorted(cdf, u, side="right"), len(weights) - 1)

    def _move_sequential(self, smc_state, arrays, k):
        ancestors = self._draw_ancestors(smc_state.normalised_weights, k)
        return [f[ancestors] for f in arrays]

    def _move_distributed(self, smc_state, arrays, k):
        comm = self.executor.comm
        n_copies = get_ncopies(
            smc_state.normalised_weights,
            smc_state.num_particles,
            comm,
            _PopulationUniform(self.rng, k),
        )
        n_copies = check_stability(
            n_copies, smc_state.num_particles, smc_state.num_particles_local, comm
        )
        packed = pack(arrays, smc_state.num_particles_local)
        return unpack(fixed_size_redistribution(packed, n_copies), arrays)

    def _move_gathered(self, smc_state, arrays, k):
        comm = self.executor.comm
        root = self.executor.rank == 0
        packed = pack(arrays, smc_state.num_particles_local)
        weights = np.ascontiguousarray(smc_state.normalised_weights, dtype=float)

        shape = (smc_state.num_particles, packed.shape[1])
        all_packed = np.empty(shape, dtype=packed.dtype) if root else None
        all_weights = np.empty(smc_state.num_particles) if root else None
        comm.Gather(packed, all_packed, root=0)
        comm.Gather(weights, all_weights, root=0)

        if root:
            all_packed = np.ascontiguousarray(all_packed[self._draw_ancestors(all_weights, k)])
        comm.Scatter(all_packed, packed, root=0)

        return unpack(packed, arrays)


class _PopulationUniform:
    """The ``rng.uniform(0, 1)`` that SMCComponents' ``get_ncopies`` draws on rank 0, as the
    event's population uniform, so it is the same on every process."""

    def __init__(self, rand, k):
        self.rand, self.k = rand, k

    def uniform(self, low=0.0, high=1.0):
        return low + (high - low) * float(self.rand.population_uniform(self.k, Site.RESAMPLE))
