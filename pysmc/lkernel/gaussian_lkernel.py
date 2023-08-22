import numpy as np
import warnings
from autograd.scipy import stats as AutoStats

try:
    from mpi4py import MPI

    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False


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

    def __init__(self, target, comm=None):
        self.D = target.dim
        self.comm = comm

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

        N = x.shape[0]
        lkernel_pdf = np.zeros(N)

        # Collect x and x_new together into X
        X = np.hstack([x, x_new])

        # Directly estimate the mean and covariance matrix of X
        if self.comm and self.comm.Get_size() > 1:
            comm = MPI.COMM_WORLD
            rank = comm.Get_rank()
            size = comm.Get_size()

            # Calculate local and global mean
            mu_X_local = np.mean(X, axis=0)
            mu_X = comm.allreduce(mu_X_local, op=MPI.SUM)

            # Calculate local and global covariance
            X_centered_local = X - mu_X
            cov_X_local = np.dot(X_centered_local.T, X_centered_local) / (X_centered_local.shape[0] - 1)
            X_centered_global = comm.allreduce(X_centered_local, op=MPI.SUM)
            cov_X_sum_global = comm.allreduce(cov_X_local, op=MPI.SUM)
            global_cov_X = cov_X_sum_global / (size * (size - 1))
            cov_X = comm.bcast(global_cov_X, root=0)
        else:
            mu_X = np.mean(X, axis=0)
            cov_X = np.cov(np.transpose(X))


        # Find mean of the joint distribution (p(x, x_new))
        mu_x, mu_xnew = mu_X[0:self.D], mu_X[self.D:2 * self.D]

        # Find covariance matrix of joint distribution (p(x, x_new))
        (cov_x_x,
            cov_x_xnew,
            cov_xnew_x,
            cov_xnew_xnew) = (cov_X[0:self.D, 0:self.D],
                            cov_X[0:self.D, self.D:2 * self.D],
                            cov_X[self.D:2 * self.D, 0:self.D],
                            cov_X[self.D:2 * self.D, self.D:2 * self.D])

        # Define new L-kernel
        def L_logpdf_x(x, x_cond):

            # Mean of approximately optimal L-kernel
            mu = (mu_x + cov_x_xnew @ np.linalg.inv(cov_xnew_xnew) @
                    (x_cond - mu_xnew))

            # Variance of approximately optimal L-kernel
            cov = (cov_x_x - cov_x_xnew @
                    np.linalg.inv(cov_xnew_xnew) @ cov_xnew_x)

            # Add ridge to avoid singularities
            cov += np.eye(self.D) * 1e-6

            # Log det covariance matrix
            sign, logdet = np.linalg.slogdet(cov)
            log_det_cov = sign * logdet

            # Inverse covariance matrix
            inv_cov = np.linalg.inv(cov)

            # Find log pdf
            logpdf = (-0.5 * log_det_cov -
                        0.5 * (x - mu).T @ inv_cov @ (x - mu))

            return logpdf

        for i in range(N):
            lkernel_pdf[i] = L_logpdf_x(x[i], x_new[i])

        return lkernel_pdf  # type: ignore

    def calculate_hmc(self, x, x_new, v, v_new):
        """
        Description:
            Calculate the Forward Kernel approximation of the optimal L-kernel
            for a Hamiltonian Monte Carlo (HMC) proposal.

        Args:
            x: Current particle positions.
            x_new: New particle positions.
            v: Current particle velocities.
            v_new: New particle velocities.

        Returns:
            log_pdf: The forward kernel approximation of the optimal L-kernel.

        Todo:
            Vectorize this function.
        """

        N = x.shape[0]
        lkernel_pdf = np.zeros(N)

        # Collect v_new and x_new together into X
        X = np.hstack([-v_new, x_new])

        # Directly estimate the mean and covariance matrix of X
        if self.comm and self.comm.Get_size() > 1:
            comm = MPI.COMM_WORLD
            rank = comm.Get_rank()
            size = comm.Get_size()

            # Calculate local and global mean
            mu_X_local = np.mean(X, axis=0)
            mu_X = comm.allreduce(mu_X_local, op=MPI.SUM)

            # Calculate local and global covariance
            X_centered_local = X - mu_X
            cov_X_local = np.dot(X_centered_local.T, X_centered_local) / (X_centered_local.shape[0] - 1)
            X_centered_global = comm.allreduce(X_centered_local, op=MPI.SUM)
            cov_X_sum_global = comm.allreduce(cov_X_local, op=MPI.SUM)
            global_cov_X = cov_X_sum_global / (size * (size - 1))
            cov_X = comm.bcast(global_cov_X, root=0)
        else:
            mu_X = np.mean(X, axis=0)
            cov_X = np.cov(np.transpose(X))

        # Find mean of the joint distribution (p(v_-new, x_new))
        mu_negvnew, mu_xnew = mu_X[0:self.D], mu_X[self.D:2 * self.D]

        # Find covariance matrix of joint distribution (p(-v_new, x_new))
        (cov_negvnew_negv,
            cov_negvnew_xnew,
            cov_xnew_negvnew,
            cov_xnew_xnew) = (cov_X[0:self.D, 0:self.D],
                            cov_X[0:self.D, self.D:2 * self.D],
                            cov_X[self.D:2 * self.D, 0:self.D],
                            cov_X[self.D:2 * self.D, self.D:2 * self.D])

        # Define new L-kernel
        def L_logpdf_vnew(negvnew, x_new):

            # Mean of approximately optimal L-kernel
            mu = (mu_negvnew + cov_negvnew_xnew @ np.linalg.inv(cov_xnew_xnew) @
                    (x_new - mu_xnew))

            # Variance of approximately optimal L-kernel
            cov = (cov_negvnew_negv - cov_negvnew_xnew @
                    np.linalg.inv(cov_xnew_xnew) @ cov_xnew_negvnew)

            # Add ridge to avoid singularities
            cov += np.eye(self.D) * 1e-6

            # Log det covariance matrix
            sign, logdet = np.linalg.slogdet(cov)
            log_det_cov = sign * logdet

            # Inverse covariance matrix
            inv_cov = np.linalg.inv(cov)

            # Find log pdf
            logpdf = (-0.5 * log_det_cov -
                        0.5 * (negvnew - mu).T @ inv_cov @ (negvnew - mu))

            return logpdf

        for i in range(N):
            lkernel_pdf[i] = L_logpdf_vnew(-v_new[i], x_new[i])

        return lkernel_pdf  # type: ignore