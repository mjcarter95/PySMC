import autograd.numpy as np

try:
    from mpi4py import MPI
    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False

from pysmc.recycling.recycling_base import RecyclingBase


class CESSRecycling(RecyclingBase):
    """Conditional Effective Sample Size Recycling

    Recycle samples generated at all iterations of the SMC sampler using
    the conditional effective sample size (CESS) recycling scheme. See [1] for details.

    [1] 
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

        index = ~np.isneginf(logw)

        if k == 0:
            if self.comm and mpi4py_installed:
                return 1 / self.comm.allreduce(np.sum(np.square(wn)), op=MPI.SUM)
            else:
                return 1 / np.sum(np.square(wn))  # type: ignore
        else:
            if self.comm:
                numer = self.comm.allreduce(np.square(np.sum(wn_old[index] * np.exp(logw[index]))))
                denom = self.comm.allreduce(np.sum(np.square(wn_old[index]) * np.square(np.exp(logw[index]))))
            else:
                numer = (N * np.square(np.sum(wn_old[index] * np.exp(logw[index]))))
                denom = np.sum(wn_old[index] * np.square(np.exp(logw[index])))

            return numer / denom
