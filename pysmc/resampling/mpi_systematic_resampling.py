import warnings
import autograd.numpy as np
from mpi4py import MPI
from pysmc.utils import mpi_cumulative_sum

"""
Parallel systematic resampling from [1].

[1] An O(log2N) Fully-Balanced Resampling Algorithm for Particle Filters
    on Distributed Memory Architectures (2021) Varsi, A., Maskell, S., & Spirakis, P.
    https://www.mdpi.com/1999-4893/14/12/342
"""


def get_ncopies(wn, N, N_local, comm):
    """
    Determine the number of copies of each particle.

    Args:
        wn: A list of normalised weights
        comm: The MPI communicator

    Returns:
        ncopies: The number of copies of each particle
    """

    # Calculate the cdf of wn
    cdf = mpi_cumulative_sum(wn, comm, include_zero=False)

    u = np.random.uniform()
    u = comm.bcast(u, root=0)

    cdf_of_i_minus_one = cdf - (wn * N)
    ncopies = np.ceil(cdf - u) - np.ceil(cdf_of_i_minus_one - u)
    ncopies = ncopies.astype(int)

    return ncopies


def redistribute_samples(x, ncopies, N, N_local, comm):
    """
    Redistribute the samples.

    Args:
        x: A list of samples to redistribute
        ncopies: The number of copies of each particle
        comm: The MPI communicator

    Returns:
        x: A list of redistributed samples
    """

    # Sort local x and ncopies
    _sorted_indices = np.argsort(ncopies)[::-1]
    _x = x[_sorted_indices]
    _ncopies = ncopies[_sorted_indices]

    # Redistribute the samples
    i = N
    P = comm.size
    while i > N_local:
        i = i >> 1
        
        # Calculate cumlative sum of ncopies
        csum = mpi_cumulative_sum(_ncopies, comm)

        # Find pivot element
        limit = i / 2
        pivot = 0
        if csum[i-1] >= limit and (csum[i-1] - _ncopies[i-1]) < limit:
            pivot = comm.rank * N_local + i

        height = int(np.log2(P))
        dist = 1
        temp = 0
        for i in range(height):
            partner = comm.rank ^ dist
            print(f"Rank {comm.rank} sending {pivot} to {partner}")

            comm.sendrecv(pivot, dest=partner, recvbuf=temp, source=partner)

            pivot += temp

            dist *= 2

        P = P>>1

    return x


def resample(x, wn, log_likelihood, N, N_local, comm):
    """
    Resample the particles.

    Args:
        x: A list of samples to resample
        wn: A set of normalised weights
        log_likelihood: The log likelihood of the current samples
        N: The total number of samples
        N_local: The number of samples on this rank
        comm: The MPI communicator

    Returns:
        x_new: A list of resampled samples
        logw_new: Weights after resampling
    """

    # Resample x
    ncopies = get_ncopies(wn, N, N_local, comm)

    # Calculate the sum of ncopies across all ranks and ensure it equals N
    ncopies_sum = comm.allreduce(np.sum(ncopies), op=MPI.SUM)

    if ncopies_sum != N:
        if comm.rank == 0:
            warnings.warn(
                f"Sum of ncopies ({ncopies_sum}) does not equal N ({N}), adjusting."
            )

        # From the `check_stability` method of `smc_components/resampling.py`
        # in the DiscreteSamplingFramework repository, see:
        # https://github.com/DiscreteVariablesTaskForce/DiscreteSamplingFramework
        idx = np.where(ncopies > 0)
        idx = idx[0][-1] + comm.rank * N_local if len(idx[0]) > 0 else np.array([-1])
        idx_MPI_dtype = MPI._typedict[idx.dtype.char]
        max_idx = np.zeros(1, dtype=idx.dtype)
        comm.Allreduce(sendbuf=[idx, idx_MPI_dtype], recvbuf=[max_idx, idx_MPI_dtype], op=MPI.MAX)

        # Find the core which has that particle, and increase/decrease its ncopies[i] till sum_of_ncopies == N
        if comm.rank * N_local <= max_idx <= (comm.rank + 1) * N_local - 1:
            ncopies[max_idx - comm.rank * N_local] -= ncopies_sum - N

        ncopies_sum = comm.allreduce(np.sum(ncopies), op=MPI.SUM)
        assert ncopies_sum == N, f"Sum of ncopies ({ncopies_sum}) does not equal N ({N})"

    print(f"Rank {comm.rank} ncopies: {ncopies}")

    # Redistribute the samples
    # x = redistribute_samples(x, ncopies, N, N_local, comm)

    # Determine new weights
    # logw = np.log(np.ones(N_local)) - N_local
    logw = (np.ones(N_local) * log_likelihood) - np.log(N_local)

    return x, logw
