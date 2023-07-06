import autograd.numpy as np
from scipy.optimize import bisect

try:
    from mpi4py import MPI
    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False


class LinearTempering():
    def calculate_phi(self, args):
        """
        Description
        -----------
        Calculate the new temperature through a linear schedule

        Parameters
        ----------
        args: Arguments required for this tempering scheme
              (k, K)

        Returns
        -------
        lambda: value of the linear schedule at iteration K
        """

        k, K = args

        if k == 0:
            return 1 / K

        increment = (1 - 1 / K) / (K - 1)

        return 1 / K + increment * k
