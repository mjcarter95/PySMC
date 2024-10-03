import autograd.numpy as np

try:
    from mpi4py import MPI
    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False


class RecyclingBase:
    """ Base class for recycling schemes.
    """

    def __init__(self, K: int, target, comm=None):
        self.K = K + 1
        self.target = target
        self.comm = comm

    def constant(self, N, k, logw, wn, wn_old):
        """
        Description:
            Calculate the CESS recycling constant.

        Args:
            wn: Normalised importance weights.
            wn_old: Normalised importance weights from the previous iteration.

        Returns:
            ess_constant: Constant used in the ESS recycling scheme.
        """

        pass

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
            _sum = np.sum(constants[: k + 1])
            for i in range(k + 1):
                ld[i] = constants[i] / _sum
            recycled_estimates[k] = ld @ mean_estimates[: k + 1, :]

        return recycled_estimates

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
            _sum = np.sum(constants[: k + 1])
            if hasattr(self.target, "constrained_dim"):
                correction = np.zeros([self.K, self.target.constrained_dim])
            else:
                correction = np.zeros([self.K, self.target.dim])
            for i in range(0, k + 1):
                ld[i] = constants[i] / _sum
                correction[i] = np.square(recycled_mean[k] - mean_estimates[i])
            recycled_estimates[k] = ld @ (
                var_estimates[: k + 1, :] + correction[: k + 1, :]
            )

        return recycled_estimates
