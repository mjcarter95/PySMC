import autograd.numpy as np

from scipy.optimize import bisect

try:
    from mpi4py import MPI
    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False


class AdaptiveTempering():
    def __init__(self, N, target, alpha=0.5, comm=None):
        self.N = N  # Number of particles
        self.target = target  # Target
        self.alpha = alpha  # ESS threshold
        self.comm = comm # MPI communicator

    def calculate_phi(self, args):
        """
        Description
        -----------
        Calculate the new temperature by maximising the ESS
        of the current set of samples.

        Parameters
        ----------
        args: Arguments required for this tempering scheme
              (old_temperature, p_logpdf_x, alpha)

        Returns
        -------
        opt_lambda: value of lambda that maximises the ESS
        """

        x_new, p_logpdf_x_new_phi_old, old_phi = args

        def _ess(new_phi):
            # Calculate logw at the new temperature
            logw = self.target.logpdf(x_new, phi=new_phi) - p_logpdf_x_new_phi_old

            # Normalise the weights
            indices = ~np.isneginf(logw)

            if self.comm and mpi4py_installed:
                max_logw_local = np.max(logw[indices])
                max_logw = np.empty(1)
                self.comm.Allreduce(max_logw_local, max_logw, op=MPI.MAX)
                max_logw = max_logw[0]
            else:
                max_logw = np.max(logw[indices])
            logw[indices] = logw[indices] - max_logw
            weights = np.exp(logw)
            if self.comm and mpi4py_installed:
                likelihood = self.comm.allreduce(np.sum(weights), op=MPI.SUM)
            else:
                likelihood = np.sum(weights)
            wn = weights / likelihood

            # Calculate the ESS
            if self.comm and mpi4py_installed:
                ESS = 1 / self.comm.allreduce(np.sum(np.square(wn)), op=MPI.SUM)
            else:
                ESS = 1 / np.sum(np.square(wn))
            
            return ESS - self.N * self.alpha 

        if _ess(1.0) >= 0:
            return 1.0

        opt_lambda = bisect(_ess, old_phi, 1)

        if self.comm and mpi4py_installed:
            opt_lambda = self.comm.bcast(opt_lambda, root=0)

        return opt_lambda
