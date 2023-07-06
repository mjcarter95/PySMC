import autograd.numpy as np


class DiagonalMMAdaption:
    def __init__(self, comm=None):
        self.comm = comm

    def adapt(self, x):
        cov = np.cov(np.transpose(x))

        return np.linalg.inv(cov)
