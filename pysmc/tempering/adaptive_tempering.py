import autograd.numpy as np
from mpi4py import MPI

from scipy.optimize import bisect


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
            if self.comm is not None:
                max_logw = self.comm.allreduce(np.max(logw[indices]), op=MPI.MAX)
            else:
                max_logw = np.max(logw[indices])
            weights = np.exp(logw)
            if self.comm is not None:
                likelihood = self.comm.allreduce(np.sum(weights), op=MPI.SUM)
            else:
                likelihood = np.sum(weights)
            wn = weights / likelihood

            # Calculate the ESS
            ESS = 1 / np.sum(np.square(wn))
            
            return ESS - self.N * self.alpha 

        if _ess(1.0) >= 0:
            return 1.0

        # If running in parallel, rank 0 will find the optimal lambda
        # and broadcast it to the other ranks
        if self.comm is not None:
            if self.comm.rank == 0:
                opt_lambda = bisect(_ess, old_phi, 1)
            else:
                opt_lambda = None
            opt_lambda = self.comm.bcast(opt_lambda, root=0)
        else:
            opt_lambda = bisect(_ess, old_phi, 1)

        return opt_lambda
