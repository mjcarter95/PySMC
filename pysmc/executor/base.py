class ExecutorBase:
    def __init__(self, P=1, rank=0):
        self.P = P
        self.rank = rank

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
