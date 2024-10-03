import autograd.numpy as np
from scipy.stats import multivariate_normal

try:
    from mpi4py import MPI
    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False

from pysmc.utils import log_sum_exp
from scipy.special import logsumexp

from pysmc.recycling.recycling_base import RecyclingBase


class BNCRecycling(RecyclingBase):
    """Bias Normalising Constant

    Recycle samples generated at all iterations of the SMC sampler using
    the bias normalising constant recycling scheme. See [1] for details.

    [1] 
    """

    def __init__(self, K: int, target, comm=None):
        self.K = K + 1
        self.target = target
        self.comm = comm

        self.dist = multivariate_normal(np.zeros(self.target.dim), np.eye(self.target.dim))

    def constant(self, logw, wn_old, x_k, x_k_minus_1, k):
        """
        Description:
            Calculate the ESS recycling constant.

        Args:
            wn: Normalised importance weights.

        Returns:
            ess_constant: Constant used in the ESS recycling scheme.
        """

        index = ~np.isneginf(logw)

        if k == 0:
            if self.comm and mpi4py_installed:
                log_likelihood = log_sum_exp(logw[index])
            else:
                log_likelihood = logsumexp(logw[index])
        else:
            lpdf = self.target.logpdf(x_k)
            qlpdf = self.dist.logpdf(x_k - x_k_minus_1)
            adjusted_weights = lpdf - qlpdf + wn_old

            index = ~np.isneginf(adjusted_weights)

            if self.comm and mpi4py_installed:
                log_likelihood = log_sum_exp(adjusted_weights[index])
            else:
                log_likelihood = logsumexp(adjusted_weights[index])

        return log_likelihood
