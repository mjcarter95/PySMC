import autograd.numpy as np

try:
    from mpi4py import MPI
    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False

from pysmc.utils import log_sum_exp
from scipy.special import logsumexp

from pysmc.recycling.recycling_base import RecyclingBase


class NCRecycling(RecyclingBase):
    """Normalising Constant

    Recycle samples generated at all iterations of the SMC sampler using
    the normalising constant recycling scheme. See [1] for details.

    [1] 
    """

    def __init__(self, K: int, target, comm=None):
        self.K = K + 1
        self.target = target
        self.comm = comm

    def constant(self, logw):
        """
        Description:
            Calculate the ESS recycling constant.

        Args:
            wn: Normalised importance weights.

        Returns:
            ess_constant: Constant used in the ESS recycling scheme.
        """

        index = ~np.isneginf(logw)

        if self.comm and mpi4py_installed:
            log_likelihood = log_sum_exp(logw[index])
        else:
            log_likelihood = logsumexp(logw[index])

        return log_likelihood 
