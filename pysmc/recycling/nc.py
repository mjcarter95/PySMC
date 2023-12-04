import autograd.numpy as np

try:
    from mpi4py import MPI
    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False

from pysmc.utils import log_sum_exp
from scipy.special import logsumexp


class NCRecycling:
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

    def recycle_mean(self, mean_estimates, constants):
        """
        Description:
            Recycle the mean estimates.

        Args:
            mean_estimates: Mean estimates.
            constants: Constants used in the ESS recycling scheme.

        Returns:
            recycled_mean: Recycled mean estimates.
        """
        if hasattr(self.target, "constrained_dim"):
            recycled_estimates = np.zeros([self.K, self.target.constrained_dim])
        else:
            recycled_estimates = np.zeros([self.K, self.target.dim])
        for k in range(self.K):
            ld = np.zeros((k + 1,))
            _constants = np.exp(constants[: k + 1] - np.max(constants[: k + 1]))

            _sum = np.sum(_constants)
            if _sum > 0:
                for i in range(k + 1):
                    ld[i] = _constants[i] / _sum
                recycled_estimates[k] = ld @ mean_estimates[: k + 1, :]
            else:
                # do not use recycling, only output current estimate
                recycled_estimates[k] = mean_estimates[k:k+1, :]

        return recycled_estimates  # type: ignore

    def recycle_variance(self, var_estimates, mean_estimates, recycled_mean, constants):
        """
        Description:
            Recycle the variance estimates.

        Args:
            var_estimates: Variance estimates.
            mean_estimates: Mean estimates.
            recycled_mean: Recycled mean estimates.
            constants: Constants used in the ESS recycling scheme.

        Returns:
            recycled_var: Recycled variance estimates.
        """

        if hasattr(self.target, "constrained_dim"):
            recycled_estimates = np.zeros([self.K, self.target.constrained_dim])
        else:
            recycled_estimates = np.zeros([self.K, self.target.dim])
        for k in range(self.K):
            ld = np.zeros((k + 1,))
            _constants = np.exp(constants[: k + 1] - np.max(constants[: k + 1]))
            _sum = np.sum(_constants)
            if _sum > 0:
                if hasattr(self.target, "constrained_dim"):
                    correction = np.zeros([self.K, self.target.constrained_dim])
                else:
                    correction = np.zeros([self.K, self.target.dim])
                for i in range(0, k + 1):
                    ld[i] = _constants[i]
                    correction[i] = np.square(recycled_mean[k] - mean_estimates[i])
                recycled_estimates[k] = ld @ (
                    var_estimates[: k + 1, :] + correction[: k + 1, :]
                )
            else:
                recycled_estimates[k] = mean_estimates[k:k + 1, :]

        return recycled_estimates