import numpy as np
import scipy as sp

try:
    from mpi4py import MPI
    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False

from pysmc.recycling.recycling_base import RecyclingBase


class ESSRecycling(RecyclingBase):
    """Effective Sample Size Recycling

    Recycle samples generated at all iterations of the SMC sampler using
    the effective sample size (ESS) recycling scheme. See [1] for details.

    [1] Nguyen, T., Septier, F., Peters, G. and Delignon, Y. (2014). Improving
    SMC sampler estimate by recycling all past simulated samples.
    """

    def __init__(self, K: int, target, iteration_selector=None, comm=None):
        self.K = K + 1
        self.target = target
        self.iteration_selector = iteration_selector
        self.comm = comm

    def constant(self, wn):
        """
        Description:
            Calculate the ESS recycling constant.

        Args:
            wn: Normalised importance weights.

        Returns:
            ess_constant: Constant used in the ESS recycling scheme.
        """
        if self.comm and mpi4py_installed:
            return 1 / self.comm.allreduce(np.sum(np.square(wn)), op=MPI.SUM)
        else:
            return 1 / np.sum(np.square(wn))  # type: ignore
