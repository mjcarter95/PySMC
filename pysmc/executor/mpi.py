from mpi4py import MPI

from pysmc.executor.base import ExecutorBase


class MPIExecutor(ExecutorBase):
    def __init__(self):
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        self.num_procs = self.comm.Get_size()

        assert self.num_procs & (self.num_procs - 1) == 0, (
            "Number of processors must be a power of 2."
        )

    def max(self, x):
        return self.comm.allreduce(x, op=MPI.MAX)

    def sum(self, x):
        return self.comm.allreduce(x, op=MPI.SUM)

    def exscan(self, x):
        result = self.comm.exscan(x, op=MPI.SUM)
        return 0 * x if result is None else result

    def gather(self, x):
        return self.comm.allgather(x)

    def bcast(self, x):
        return self.comm.bcast(x, root=0)

    def barrier(self):
        self.comm.Barrier()
