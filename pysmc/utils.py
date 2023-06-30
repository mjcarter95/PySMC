import autograd.numpy as np
from mpi4py import MPI


def mpi_cumulative_sum(x, comm, include_zero=False):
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
