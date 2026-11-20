import numpy as np
from mpi4py import MPI
from scipy.special import logsumexp

from pysmc.executor.base import ExecutorBase


def LSE(xmem, ymem, dt):
    """
    From https://github.com/UoL-SignalProcessingGroup/SMCComponents/blob/main/smccomponents/utils.py
    """
    x = np.frombuffer(xmem, dtype="d")
    y = np.frombuffer(ymem, dtype="d")
    y[:] = logsumexp(np.hstack((x, y)))


class MPIExecutor(ExecutorBase):
    def __init__(self):
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.num_procs = self.comm.Get_size()

        # print(self.rank, self.num_procs)
        # import sys; sys.exit()

        assert self.num_procs & (self.num_procs - 1) == 0, (
            "Number of processors must be a power of 2."
        )

    def max(self, x):
        return self.comm.allreduce(x, op=MPI.MAX)

    def sum(self, x):
        return self.comm.allreduce(x, op=MPI.SUM)

    def weighted_sum(self, x, w):
        return self.comm.allreduce(w.T @ x, op=MPI.SUM)

    def gather(self, x):
        return self.comm.allgather(x)

    def reduce(self, x):
        return self.comm.allreduce(x, op=MPI.SUM)

    def bcast(self, x):
        return self.comm.bcast(x, root=0)

    def logsumexp(self, x):
        """
        From https://github.com/UoL-SignalProcessingGroup/SMCComponents/blob/main/smccomponents/utils.py
        """
        op = MPI.Op.Create(LSE, commute=True)
        log_sum = np.zeros_like(1, x.dtype)
        MPI_dtype = MPI._typedict[x.dtype.char]
        leaf_node = np.array([-np.inf]).astype(x.dtype) if len(x) == 0 else logsumexp(x)

        MPI.COMM_WORLD.Allreduce(
            sendbuf=[leaf_node, MPI_dtype], recvbuf=[log_sum, MPI_dtype], op=op
        )

        op.Free()

        return log_sum

    def cumsum(self, x):
        pass

    def weighted_mean_covar(self, X, w):
        """Weighted mean and covariance of the rows of X over all processes.

        Matches :meth:`SequentialExecutor.weighted_mean_covar` (``np.average`` and
        ``np.cov(aweights=w)``): the mean is sum(w x) / sum(w) and the covariance is
        normalised by v1 - v2 / v1, with v1 = sum(w) and v2 = sum(w^2), the unbiased estimate
        for equal weights.
        """
        v1 = self.sum(np.sum(w))
        v2 = self.sum(np.sum(np.square(w)))
        mean = self.reduce(w @ X) / v1
        shifted = X - mean
        covar = self.reduce((w[:, np.newaxis] * shifted).T @ shifted) / (v1 - v2 / v1)

        return mean, covar

    def barrier(self):
        self.comm.Barrier()
