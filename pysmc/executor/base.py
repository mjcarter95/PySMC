import numpy as np


def gather_all(x, executor):
    """Concatenate a per-particle array from every process, in rank order."""
    gathered = executor.gather(np.asarray(x))
    if isinstance(gathered, list):
        return np.concatenate([np.atleast_1d(g) for g in gathered])
    return np.asarray(gathered)


class ExecutorBase:
    def __init__(self):
        self.num_procs = 1
        self.rank = 0

    def max(self, x):
        pass

    def sum(self, x):
        pass

    def weighted_sum(self, x, w):
        pass

    def gather(self, x):
        pass

    def bcast(self, x):
        pass

    def logsumexp(self, x):
        pass

    def cumsum(self, x):
        pass
