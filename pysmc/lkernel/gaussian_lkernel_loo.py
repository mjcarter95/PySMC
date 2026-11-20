import autograd.numpy as np

try:
    from mpi4py import MPI  # noqa: F401

    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False

from pysmc.lkernel.base import LKernelBase


class GaussianApproxLOOLKernel(LKernelBase):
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

    def __init__(self, target, N: int, forward_kernel, comm=None):
        self.target = target
        self.N = N
        self.forward_kernel = forward_kernel
        self.comm = comm

    def calculate_rw(self, x, x_new):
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
            X_all_loo = np.concatenate([X_all[0:glo_ind, :], X_all[glo_ind + 1 :, :]], axis=0)

            mu_X = np.mean(X_all_loo, axis=0)
            cov_X = np.cov(np.transpose(X_all_loo))

            # Find mean of the joint distribution (p(x, x_new))
            mu_x, mu_xnew = mu_X[0 : self.target.dim], mu_X[self.target.dim : 2 * self.target.dim]

            # Find covariance matrix of joint distribution (p(x, x_new))
            (cov_x_x, cov_x_xnew, cov_xnew_x, cov_xnew_xnew) = (
                cov_X[0 : self.target.dim, 0 : self.target.dim],
                cov_X[0 : self.target.dim, self.target.dim : 2 * self.target.dim],
                cov_X[self.target.dim : 2 * self.target.dim, 0 : self.target.dim],
                cov_X[self.target.dim : 2 * self.target.dim, self.target.dim : 2 * self.target.dim],
            )

            # Mean of approximately optimal L-kernel
            mu = mu_x + cov_x_xnew @ np.linalg.pinv(cov_xnew_xnew) @ (x_new[i] - mu_xnew)

            # Variance of approximately optimal L-kernel
            cov = cov_x_x - cov_x_xnew @ np.linalg.pinv(cov_xnew_xnew) @ cov_xnew_x

            # Add ridge to avoid singularities
            cov += np.eye(self.target.dim) * 1e-10

            # Log det covariance matrix. With the ridge the covariance should be positive
            # definite; if it isn't, the Gaussian density doesn't exist, so fail loudly rather
            # than flip the sign of the log determinant (or produce 0 * -inf = NaN).
            sign, log_det_cov = np.linalg.slogdet(cov)
            if sign <= 0:
                raise np.linalg.LinAlgError(
                    "The leave-one-out L-kernel covariance is not positive definite."
                )

            # Inverse covariance matrix
            inv_cov = np.linalg.inv(cov)

            # Find log pdf
            lkernel_pdf[i] = -0.5 * log_det_cov - 0.5 * (x[i] - mu).T @ inv_cov @ (x[i] - mu)

        return lkernel_pdf  # type: ignore

    def calculate_hmc(self, v_new, x_new):
        raise NotImplementedError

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

        logw_new = logw + p_logpdf_xnew - p_logpdf_x + lkernel_logpdf - q_logpdf

        return logw_new
