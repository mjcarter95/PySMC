import warnings

import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor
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

    On one process the ancestors are drawn with ``rng.choice``. Under MPI, with SMCComponents
    installed, the number of copies of each particle is drawn in parallel and the particles are
    redistributed between processes (Varsi et al.); without it, the particles are gathered to
    rank 0, resampled there and scattered back. Under MPI all the per-particle arrays are stacked
    into one matrix, so they are redistributed (or gathered and scattered) once.
    """

    def _move(self, smc_state, fields):
        if isinstance(self.executor, SequentialExecutor):
            return self._move_sequential(smc_state, fields)
        if smccomponents_available:
            return self._move_distributed(smc_state, fields)
        return self._move_gathered(smc_state, fields)

    def _draw_ancestors(self, weights):
        num_particles = len(weights)
        indices = np.linspace(0, num_particles - 1, num_particles, dtype=int)
        return self.rng.choice(indices, size=num_particles, replace=True, p=weights)

    def _move_sequential(self, smc_state, fields):
        ancestors = self._draw_ancestors(smc_state.normalised_weights)
        return [f[ancestors] for f in fields]

    def _move_distributed(self, smc_state, fields):
        comm = self.executor.comm
        n_copies = get_ncopies(
            smc_state.normalised_weights, smc_state.num_particles, comm, self.rng
        )
        n_copies = check_stability(
            n_copies, smc_state.num_particles, smc_state.num_particles_local, comm
        )
        packed = pack(fields, smc_state.num_particles_local)
        return unpack(fixed_size_redistribution(packed, n_copies), fields)

    def _move_gathered(self, smc_state, fields):
        comm = self.executor.comm
        root = self.executor.rank == 0
        packed = pack(fields, smc_state.num_particles_local)
        weights = np.ascontiguousarray(smc_state.normalised_weights, dtype=float)

        shape = (smc_state.num_particles, packed.shape[1])
        all_packed = np.empty(shape, dtype=packed.dtype) if root else None
        all_weights = np.empty(smc_state.num_particles) if root else None
        comm.Gather(packed, all_packed, root=0)
        comm.Gather(weights, all_weights, root=0)

        if root:
            all_packed = np.ascontiguousarray(all_packed[self._draw_ancestors(all_weights)])
        comm.Scatter(all_packed, packed, root=0)

        return unpack(packed, fields)
