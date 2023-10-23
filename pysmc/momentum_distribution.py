import autograd.numpy as np
from scipy.stats import multivariate_normal


class MomentumDistribution:
    def __init__(self, target, adaption_method=None):
        self.target = target
        self.adaption_method = adaption_method
        self.cov = np.eye(self.target.dim)
        self.dist = multivariate_normal(np.zeros(self.target.dim), self.cov)

    def rvs(self, N):
        """
        Description:
            Sample from the momentum distribution.

        Returns:
            v: Sampled momentum.
        """
        v = self.dist.rvs(N)
        if self.target.dim == 1:
            v = v[:, np.newaxis]

        return v


    def adapt_mm(self, x):
        """
        Description:
            Adapt the momentum distribution using the method of moving means.

        Args:
            x: Sampled momentum.

        Returns:
            None.
        """

        if self.adaption_method:
            self.cov = self.adaption_method.adapt(x)
            self.dist = multivariate_normal(np.zeros(self.target.dim), self.cov)
