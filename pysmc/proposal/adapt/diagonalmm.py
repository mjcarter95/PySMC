import autograd.numpy as np


class DiagonalMMAdapt:
    def __init__(self, comm):
        self.comm = comm

    def adapt(self, x):
        
        if self.comm:
            # Calculate the covariance of x over all processes

        else:
            cov = np.cov(np.transpose(x))