import autograd.numpy as np
from scipy.stats import multivariate_normal

try:
    from mpi4py import MPI
    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False

from pysmc.utils import log_sum_exp


class BNCRecycling:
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
                log_likelihood = np.max(logw[index]) + np.log(np.sum(np.exp(logw[index] - np.max(logw[index]))))
        else:
            lpdf = self.target.logpdf(x_k)
            qlpdf = self.dist.logpdf(x_k - x_k_minus_1)
            adjusted_weights = lpdf - qlpdf + wn_old

            index = ~np.isneginf(adjusted_weights)

            if self.comm and mpi4py_installed:
                log_likelihood = log_sum_exp(adjusted_weights[index])
            else:
                log_likelihood = np.max(adjusted_weights[index]) + np.log(
                    np.sum(np.exp(adjusted_weights[index] - np.max(adjusted_weights[index])))
                )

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
            for i in range(k + 1):
                ld[i] = _constants[i] / _sum
            recycled_estimates[k] = ld @ mean_estimates[: k + 1, :]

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
            if hasattr(self.target, "constrained_dim"):
                correction = np.zeros([self.K, self.target.constrained_dim])
            else:
                correction = np.zeros([self.K, self.target.dim])
            for i in range(0, k + 1):
                ld[i] = _constants[i] / _sum
                correction[i] = np.square(recycled_mean[k] - mean_estimates[i])
            recycled_estimates[k] = ld @ (
                var_estimates[: k + 1, :] + correction[: k + 1, :]
            )

        return recycled_estimates
