import numpy as np

from scipy.special import logsumexp

from pysmc.executor.base import ExecutorBase


class SequentialExecutor(ExecutorBase):
    def max(self, x):
        return np.max(x)

    def sum(self, x):
        return np.sum(x)

    def weighted_sum(self, x, w):
        return w.T @ x

    def gather(self, x):
        return x

    def reduce(self, x):
        return x

    def bcast(self, x):
        return x

    def logsumexp(self, x):
        return logsumexp(x)

    def cumsum(self, x):
        return np.cumsum(x)
