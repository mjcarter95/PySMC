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
        loc_n, D = X.shape[0], X.shape[1]

        loc_mean = w.T @ X
        mean = self.reduce(loc_mean)

        x_shift = X - mean

        if D == 1:
            loc_covar = w.T @ np.square(x_shift)
        else:
            loc_covar = np.zeros((D, D))
            for i in range(loc_n):
                xv = x_shift[i][np.newaxis]
                loc_covar += w[i] * xv.T @ xv

        covar = self.reduce(loc_covar)

        return mean, covar

    def barrier(self):
        self.comm.Barrier()
