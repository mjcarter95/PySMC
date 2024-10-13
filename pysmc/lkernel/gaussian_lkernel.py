import numpy as np
from scipy.stats import multivariate_normal

from pysmc.executor.sequential import SequentialExecutor
from pysmc.utils import weighted_mean_covar


class GaussianApproxLKernel:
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

    def __init__(self, target, N: int, executor=SequentialExecutor()):
        self.target = target
        self.N = N
        self.executor = executor
        
    def calculate_rw(self, x, x_new):
        """
        Description:
            Calculate the Forward Kernel approximation of the optimal L-kernel
            for a random walk proposal.

        Args:
            x: Current particle positions.
            x_new: New particle positions.

        Returns:
            log_pdf: The forward kernel approximation of the optimal L-kernel.

        Todo:
            Vectorize this function.
        """

        lkernel_pdf = np.zeros(x.shape[0])

        # Collect x and x_new together into X
        X = np.hstack([x, x_new])

        # Directly estimate the mean and covariance matrix of X
        mu_X, cov_X = weighted_mean_covar(X, np.ones(x.shape[0]) / self.N, self.executor)

        # Find mean of the joint distribution (p(x, x_new))
        mu_x, mu_xnew = mu_X[0:self.target.dim], mu_X[self.target.dim:2 * self.target.dim]

        # Find covariance matrix of joint distribution (p(x, x_new))
        (cov_x_x,
            cov_x_xnew,
            cov_xnew_x,
            cov_xnew_xnew) = (cov_X[0:self.target.dim, 0:self.target.dim],
                            cov_X[0:self.target.dim, self.target.dim:2 * self.target.dim],
                            cov_X[self.target.dim:2 * self.target.dim, 0:self.target.dim],
                            cov_X[self.target.dim:2 * self.target.dim, self.target.dim:2 * self.target.dim])

        # Variance of approximately optimal L-kernel
        cov = (cov_x_x - cov_x_xnew @
                np.linalg.pinv(cov_xnew_xnew) @ cov_xnew_x)

        # Add ridge to avoid singularities
        cov += np.eye(self.target.dim) * 1e-6

        # Log det covariance matrix
        sign, logdet = np.linalg.slogdet(cov)
        log_det_cov = sign * logdet

        # Inverse covariance matrix
        inv_cov = np.linalg.inv(cov)

        # Define new L-kernel
        def L_logpdf_x(x, x_cond):

            # Mean of approximately optimal L-kernel
            mu = (mu_x + cov_x_xnew @ np.linalg.pinv(cov_xnew_xnew) @
                    (x_cond - mu_xnew))

            # Find log pdf
            logpdf = multivariate_normal.logpdf(x, mu, cov)

            return logpdf

        for i in range(x.shape[0]):
            lkernel_pdf[i] = L_logpdf_x(x[i], x_new[i])

        return lkernel_pdf  # type: ignore

    def calculate_hmc(self, v_new, x_new):
        """
        Description:
            Calculate the Forward Kernel approximation of the optimal L-kernel
            for a Hamiltonian Monte Carlo (HMC) proposal.

        Args:
            v_new: New particle velocities.
            x_new: New particle positions.

        Returns:
            log_pdf: The forward kernel approximation of the optimal L-kernel.

        Todo:
            Vectorize this function.
        """

        lkernel_pdf = np.zeros(x_new.shape[0])

        # Collect v_new and x_new together into X
        X = np.hstack([-v_new, x_new])

        # Directly estimate the mean and covariance matrix of X
        mu_X, cov_X = weighted_mean_covar(X, np.ones(x_new.shape[0]) / self.N, self.executor)

        # Find mean of the joint distribution (p(v_-new, x_new))
        mu_negvnew, mu_xnew = mu_X[0:self.target.dim], mu_X[self.target.dim:2 * self.target.dim]

        # Find covariance matrix of joint distribution (p(-v_new, x_new))
        (cov_negvnew_negv,
            cov_negvnew_xnew,
            cov_xnew_negvnew,
            cov_xnew_xnew) = (cov_X[0:self.target.dim, 0:self.target.dim],
                            cov_X[0:self.target.dim, self.target.dim:2 * self.target.dim],
                            cov_X[self.target.dim:2 * self.target.dim, 0:self.target.dim],
                            cov_X[self.target.dim:2 * self.target.dim, self.target.dim:2 * self.target.dim])

        # Variance of approximately optimal L-kernel
        cov = (cov_negvnew_negv - cov_negvnew_xnew @
                np.linalg.pinv(cov_xnew_xnew) @ cov_xnew_negvnew)

        # Add ridge to avoid singularities
        cov += np.eye(self.target.dim) * 1e-6

        # Define new L-kernel
        def L_logpdf_vnew(negvnew, x_new):

            # Mean of approximately optimal L-kernel
            mu = (mu_negvnew + cov_negvnew_xnew @ np.linalg.pinv(cov_xnew_xnew) @
                    (x_new - mu_xnew))
            
            # Find log pdf
            logpdf = multivariate_normal.logpdf(negvnew, mu, cov)

            return logpdf

        for i in range(x_new.shape[0]):
            lkernel_pdf[i] = L_logpdf_vnew(-v_new[i], x_new[i])

        return lkernel_pdf  # type: ignore
