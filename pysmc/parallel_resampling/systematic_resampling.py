import warnings
import autograd.numpy as np
from mpi4py import MPI

"""
Parallel systematic resampling from [1].

[1] An O(log2N) Fully-Balanced Resampling Algorithm for Particle Filters
    on Distributed Memory Architectures (2021) Varsi, A., Maskell, S., & Spirakis, P.
    https://www.mdpi.com/1999-4893/14/12/342
"""


def cumulative_sum(x, comm, include_zero=False):
    """
    Calculate the cumulative sum of x.

    Args:
        x: A list of numbers
        comm: The MPI communicator
    
    Returns:
        Cumulative sum of x for the current rank
    """

    # Calculate the ranks cumulative sum
    csum = np.cumsum(x)

    if include_zero and comm.rank == 0:
        csum = np.insert(csum, 0, 0)

    # Calculate the adjustment
    adjustment = comm.scan(csum[-1], op=MPI.SUM)

    # Adjust the cumulative sum
    if comm.rank < comm.size - 1:
        comm.send(adjustment, dest=comm.rank + 1)

    if comm.rank > 0:
        adjustment = comm.recv(source=comm.rank - 1)
        csum += adjustment

    return csum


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
    cdf = cumulative_sum(wn, comm, include_zero=False)

    u = np.random.uniform()
    u = comm.bcast(u, root=0)

    cdf_of_i_minus_one = cdf - (wn * N)
    ncopies = np.ceil(cdf - u) - np.ceil(cdf_of_i_minus_one - u).astype(int)

    return ncopies


def redistribute_samples(x, ncopies, comm):
    """
    Redistribute the samples.

    Args:
        x: A list of samples to redistribute
        ncopies: The number of copies of each particle
        comm: The MPI communicator

    Returns:
        x: A list of redistributed samples
    """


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

        # From the `check_stability` of `smc_components/resampling.py` of the
        # DiscreteSamplingFramework repository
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

    # Redistribute the samples
    x = redistribute_samples(x, ncopies, comm)

    # Determine new weights
    # logw = np.log(np.ones(N_local)) - N_local
    logw = (np.ones(N_local) * log_likelihood) - np.log(N_local)

    return x, logw
