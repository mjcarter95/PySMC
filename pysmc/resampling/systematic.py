import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor
from pysmc.random import Site
from pysmc.resampling.base import ResamplingBase, pack, unpack


def systematic_copies(weights, u, num_particles, executor):
    """Number of copies of each of this process's particles under systematic resampling.

    The N points ``(j + u) / N``, j = 0, ..., N - 1, share one uniform ``u``, and particle i
    gets as many copies as there are points in its slice of the weights' cumulative sum. The
    sum is computed in integers: each weight becomes ``W_i = floor(w_i 2^b)`` and the global
    prefix ``C_i`` comes from a local cumulative sum plus an exclusive scan over the processes,
    so the counts are exact and always sum to N, with no repair. With ``T = C_N`` and
    ``U = floor(u T)``, particle i gets ``floor((N C_i + U) / T) - floor((N C_{i-1} + U) / T)``.
    ``b`` keeps ``N T`` within ``int64``; a weight below ``2^-b`` gets no copies.

    Args:
        weights: Normalised weights of this process's particles (they sum to 1 over all
            processes).
        u: The resampling uniform, in (0, 1), the same on every process.
        num_particles: N, the number of particles over all processes.
        executor: Executor the sampler runs on.

    Returns:
        ``int64`` copies, one per particle on this process.
    """
    bits = 61 - max(int(num_particles - 1).bit_length(), 0)
    scaled = np.floor(np.clip(np.asarray(weights, dtype=float), 0.0, 1.0) * 2.0**bits)
    fixed = scaled.astype(np.int64)
    local = np.cumsum(fixed)
    local_total = int(local[-1]) if len(local) else 0
    prefix = local + executor.exscan(local_total)
    total = int(executor.sum(local_total))
    if total <= 0:
        raise ValueError("Can't resample: every particle's weight is zero (or below 2^-61 / N).")
    offset = int(u * total)
    upper = (num_particles * prefix + offset) // total
    lower = (num_particles * (prefix - fixed) + offset) // total
    return (upper - lower).astype(np.int64)


class SystematicResampling(ResamplingBase):
    """Systematic resampling: N evenly spaced points with one random offset pick the ancestors.

    The offset is the draw event's population uniform (see :mod:`pysmc.random`), so every
    process computes it without communicating, and the copy counts are exact integers (see
    :func:`systematic_copies`). Copies of particle i fill the slots before those of particle
    i + 1. On one process the particles are repeated in place; under MPI every per-particle
    array is packed into one integer matrix and redistributed between processes in O(log N)
    exchanges (:mod:`pysmc.resampling.distributed`), and each slot ends up with the ancestor
    it has on one process.

    Systematic resampling has lower variance than multinomial resampling, and it moves the
    fewest particles between processes.
    """

    def _move(self, smc_state, arrays):
        # Every process moves to the next draw event, and draws the same offset
        k = self.rng.advance()
        u = float(self.rng.population_uniform(k, Site.RESAMPLE))
        copies = systematic_copies(
            smc_state.normalised_weights, u, smc_state.num_particles, self.executor
        )
        if isinstance(self.executor, SequentialExecutor):
            ancestors = np.repeat(np.arange(len(copies)), copies)
            return [a[ancestors] for a in arrays]

        from pysmc.resampling.distributed import fixed_size_redistribution

        packed = pack(arrays, smc_state.num_particles_local)
        moved = fixed_size_redistribution(self.executor.comm, packed, copies)
        return unpack(moved, arrays)
