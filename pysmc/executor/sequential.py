import numpy as np

from pysmc.executor.base import ExecutorBase


class SequentialExecutor(ExecutorBase):
    def max(self, x):
        return np.max(x)

    def sum(self, x):
        return x

    def exscan(self, x):
        return 0 * x

    def gather(self, x):
        return x

    def bcast(self, x):
        return x

    def barrier(self):
        pass
