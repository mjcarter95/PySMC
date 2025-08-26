import autograd.numpy as np
from scipy.stats import multivariate_normal
from pysmc.executor.sequential import SequentialExecutor


class GaussianApproxLOOLKernel:
    """Gaussian L Kernel

    The Gaussian approximation of the optimal L-kernel presented
    in [1]. This implementation is based on the code presented in [2].

    [1] Green, P., Moore, R., Jackson, R., Li, J. and Maskell, S. (2020).
    Increasing the efficiency of Sequential Monte Carlo samplers through the
    use of approximately optimal L-kernels.

    [2] https://github.com/plgreenLIRU/SMC_approx_optL

    Attributes:
        D: Dimensionality of the target distribution
    """

    def __init__(self, executor=SequentialExecutor()):
        self.executor = executor

    def calculate_rw(self, smc_state):
        """
        Description:
            Calculate the Forward Kernel approximation of the optimal L-kernel
            for a random walk proposal using Leave-one-out scheme and welford's method for updating covariance.

        Args:
            x: Current particle positions.
            x_new: New particle positions.

        Returns:
            log_pdf: The forward kernel approximation of the optimal L-kernel.

        Todo:
            Vectorize this function.
        """

        lkernel_pdf = np.zeros(smc_state.num_particles_local)
        # Collect x and x_new together into X
        N = smc_state.positions.shape[0]
        X = np.hstack([smc_state.positions_old, smc_state.positions])
        mu_X_N, cov_X_N = self.executor.weighted_mean_covar(X, np.ones(smc_state.num_particles_local) / (smc_state.num_particles-1))

        mu_X_N_times_N = mu_X_N * N
        cov_X_N_times_Nminus1 = cov_X_N * (N - 1)

        for i in range(smc_state.positions.shape[0]):
            # Directly estimate the mean and covariance matrix of X
            # Calculate local and global mean
            mu_X = (mu_X_N_times_N - X[i]) / (N - 1)
            residual = X[i] - mu_X_N
            residual = residual[:, np.newaxis]
            cov_X = (cov_X_N_times_Nminus1 - N / (N - 1) * (residual @ residual.T)) / (N - 2)

            # Find mean of the joint distribution (p(x, x_new))
            mu_x, mu_xnew = mu_X[0:smc_state.target.dim], mu_X[smc_state.target.dim:2 * smc_state.target.dim]

            # Find covariance matrix of joint distribution (p(x, x_new))
            (cov_x_x,
            cov_x_xnew,
            cov_xnew_x,
            cov_xnew_xnew) = (cov_X[0:smc_state.target.dim, 0:smc_state.target.dim],
                              cov_X[0:smc_state.target.dim, smc_state.target.dim:2 * smc_state.target.dim],
                              cov_X[smc_state.target.dim:2 * smc_state.target.dim, 0:smc_state.target.dim],
                              cov_X[smc_state.target.dim:2 * smc_state.target.dim, smc_state.target.dim:2 * smc_state.target.dim])

            # Mean of approximately optimal L-kernel
            mu = (mu_x + cov_x_xnew @ np.linalg.pinv(cov_xnew_xnew) @ (smc_state.positions[i] - mu_xnew))

            # Variance of approximately optimal L-kernel
            cov = (cov_x_x - cov_x_xnew @ np.linalg.pinv(cov_xnew_xnew) @ cov_xnew_x)

            # Add ridge to avoid singularities
            cov += np.eye(smc_state.target.dim) * 1e-10

            # Log det covariance matrix
            # sign, logdet = np.linalg.slogdet(cov)
            # log_det_cov = sign * logdet

            # Inverse covariance matrix
            # inv_cov = np.linalg.inv(cov)

            # Find log pdf
            # lkernel_pdf[i] = (-0.5 * log_det_cov - 0.5 * (smc_state.positions_old[i] - mu).T @ inv_cov @ (smc_state.positions_old[i] - mu))
            lkernel_pdf[i] = multivariate_normal.logpdf(smc_state.positions_old[i], mu, cov)

        return lkernel_pdf  # type: ignore

    def calculate_hmc(self, smc_state):
        """
        Description:
            Calculate the Forward Kernel approximation of the optimal L-kernel
            for a random walk proposal using Leave-one-out scheme and welford's method for updating covariance.

        Args:
            x: Current particle positions.
            x_new: New particle positions.

        Returns:
            log_pdf: The forward kernel approximation of the optimal L-kernel.

        Todo:
            Vectorize this function.
        """

        lkernel_pdf = np.zeros(smc_state.num_particles_local)

        # Collect -v_new and x_new together into X
        N = smc_state.positions.shape[0]
        X = np.hstack([-smc_state.momenta, smc_state.positions])
        mu_X_N, cov_X_N = self.executor.weighted_mean_covar(X, np.ones(smc_state.num_particles_local) / (smc_state.num_particles - 1))
        mu_X_N_times_N = mu_X_N * N
        cov_X_N_times_Nminus1 = cov_X_N * (N-1)

        for i in range(smc_state.num_particles_local):
            # Directly estimate the mean and covariance matrix of X
            # Calculate local and global mean
            mu_X = (mu_X_N_times_N - X[i]) / (N-1)
            residual = X[i] - mu_X_N
            residual = residual[:, np.newaxis]
            cov_X = (cov_X_N_times_Nminus1 - N/(N-1) * (residual @ residual.T)) / (N-2)

            # Find mean of the joint distribution (p(-v_new, x_new))
            mu_negvnew, mu_xnew = mu_X[0:smc_state.target.dim], mu_X[smc_state.target.dim:2 * smc_state.target.dim]

            # Find covariance matrix of joint distribution (p(-v_new, x_new))
            (cov_negvnew_negv,
            cov_negvnew_xnew,
            cov_xnew_negvnew,
            cov_xnew_xnew) = (cov_X[0:smc_state.target.dim, 0:smc_state.target.dim],
                            cov_X[0:smc_state.target.dim, smc_state.target.dim:2 * smc_state.target.dim],
                            cov_X[smc_state.target.dim:2 * smc_state.target.dim, 0:smc_state.target.dim],
                            cov_X[smc_state.target.dim:2 * smc_state.target.dim, smc_state.target.dim:2 * smc_state.target.dim])

            # Mean of approximately optimal L-kernel
            mu = (mu_negvnew + cov_negvnew_xnew @ np.linalg.pinv(cov_xnew_xnew) @ (smc_state.positions[i] - mu_xnew))

            # Variance of approximately optimal L-kernel
            cov = (cov_negvnew_negv - cov_negvnew_xnew @ np.linalg.pinv(cov_xnew_xnew) @ cov_xnew_negvnew)

            # Add ridge to avoid singularities
            cov += np.eye(smc_state.target.dim) * 1e-10

            # Log det covariance matrix
            # sign, logdet = np.linalg.slogdet(cov)
            # log_det_cov = sign * logdet

            # Inverse covariance matrix
            # inv_cov = np.linalg.inv(cov)

            # Find log pdf
            # lkernel_pdf[i] = (-0.5 * log_det_cov - 0.5 * (-smc_state.momenta[i] - mu).T @ inv_cov @ (-smc_state.momenta[i] - mu))
            lkernel_pdf[i] = multivariate_normal.logpdf(-smc_state.momenta[i], mu, cov)

        return lkernel_pdf  # type: ignore