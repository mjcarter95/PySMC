import autograd.numpy as np
from scipy.stats import multivariate_normal

try:
    from mpi4py import MPI

    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False

from pysmc.utils import mpi_weighted_mean_covar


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

    def __init__(self, target, N: int, forward_kernel, comm=None, mode='standard'):
        self.target = target
        self.N = N
        self.forward_kernel = forward_kernel
        self.comm = comm
        self.mode = mode

    def calculate_rw(self, x, x_new):
        if self.mode == 'standard':
            lkernel_pdf = self.calculate_rw_standard(x, x_new)
        elif self.mode == 'LOO':
            lkernel_pdf = self.calculate_rw_loo(x, x_new)

        return lkernel_pdf

    def calculate_rw_standard(self, x, x_new):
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
        if self.comm and self.comm.Get_size() > 1:
            mu_X, cov_X = mpi_weighted_mean_covar(X, np.ones(x.shape[0]) / self.N, self.comm)
        else:
            mu_X = np.mean(X, axis=0)
            cov_X = np.cov(np.transpose(X))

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

    def calculate_rw_loo(self, x, x_new):
        """
        Description:
            Calculate the Forward Kernel approximation of the optimal L-kernel
            for a random walk proposal using Leave-one-out scheme.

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
        X_all = self.comm.allgather(X)
        X_all = np.concatenate(X_all, axis=0)
        for i in range(x.shape[0]):
            # Directly estimate the mean and covariance matrix of X
            # Calculate local and global mean
            glo_ind = i + self.comm.rank * x.shape[0]
            X_all_loo = np.concatenate([X_all[0:glo_ind, :], X_all[glo_ind+1:, :]], axis=0)

            mu_X = np.mean(X_all_loo, axis=0)
            cov_X = np.cov(np.transpose(X_all_loo))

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

            # Mean of approximately optimal L-kernel
            mu = (mu_x + cov_x_xnew @ np.linalg.pinv(cov_xnew_xnew) @ (x_new[i] - mu_xnew))

            # Variance of approximately optimal L-kernel
            cov = (cov_x_x - cov_x_xnew @ np.linalg.pinv(cov_xnew_xnew) @ cov_xnew_x)

            # Add ridge to avoid singularities
            cov += np.eye(self.target.dim) * 1e-10

            # Log det covariance matrix
            sign, logdet = np.linalg.slogdet(cov)
            log_det_cov = sign * logdet

            # Inverse covariance matrix
            inv_cov = np.linalg.inv(cov)

            # Find log pdf
            lkernel_pdf[i] = (-0.5 * log_det_cov - 0.5 * (x[i] - mu).T @ inv_cov @ (x[i] - mu))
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
        if self.comm and self.comm.Get_size() > 1:
            mu_X, cov_X = mpi_weighted_mean_covar(X, np.ones(x_new.shape[0]) / self.N, self.comm)
        else:
            mu_X = np.mean(X, axis=0)
            cov_X = np.cov(np.transpose(X))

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

    def update_weights(self, logw, x, x_new, v=None, v_new=None, phi_new=None, phi_old=None):
        """
        Description:
            Update the particle weights using the Forward Kernel approximation
            of the optimal L-kernel.

        Args:
            logw: Current particle log weights.
            x: Current particle positions.
            x_new: New particle positions.
            v: Current particle velocities.
            v_new: New particle velocities.

        Returns:
            logw: Updated particle log weights.
        """

        # Evaluate the target distribution, l kernel and forward kernel
        p_logpdf_x = self.target.logpdf(x)
        p_logpdf_xnew = self.target.logpdf(x_new)

        if v is None and v_new is None:
            lkernel_logpdf = self.calculate_rw(x, x_new)
            q_logpdf = self.forward_kernel.logpdf(x, x_new)
        else:
            lkernel_logpdf = self.calculate_hmc(v_new, x_new)
            q_logpdf = self.forward_kernel.logpdf(v)

        logw_new = (
            logw + p_logpdf_xnew - p_logpdf_x + lkernel_logpdf - q_logpdf
        )

        return logw_new
