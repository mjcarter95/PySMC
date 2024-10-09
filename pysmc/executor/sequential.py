import numpy as np

from scipy.special import logsumexp

from pysmc.executor.base import ExecutorBase


class SequentialExecutor(ExecutorBase):
    def __init__(self):
        self.P = 1
        self.rank = 0

    def max(self, x):
        return np.max(x)

    def sum(self, x):
        return np.sum(x)

    def weighted_sum(self, x, w):
        return np.sum(x * w)

    def gather(self, x):
        return x

    def bcast(self, x):
        return x

    def logsumexp(self, x):
        return logsumexp(x)

    def cumsum(self, x):
        return np.cumsum(x)
