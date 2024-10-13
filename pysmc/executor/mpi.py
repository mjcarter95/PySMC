from mpi4py import MPI

from pysmc.executor.base import ExecutorBase


class MPIExecutor(ExecutorBase):
    def __init__(self):
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.num_procs = self.comm.Get_size()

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
        pass

    def cumsum(self, x):
        pass
