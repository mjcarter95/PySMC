import numpy as np
import scipy as sp

from pysmc.recycling.utils import ParetoDist

try:
    from mpi4py import MPI  # noqa: F401

    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False


def select_iteration_ess(constants: np.ndarray, comm=None):
    K = constants.shape[0]
    drop_cnt = 0
    drop_iter = 0

    for k in range(K):
        _const_raw = constants[: k + 1]
        _this_const = constants[k]
        if k > 2:
            if drop_iter == 0:
                mu = np.mean(_const_raw[:-1])
                std = np.std(_const_raw[:-1]) + 3.0
                if sp.stats.norm.pdf(_this_const, loc=mu, scale=std) < 0.01:
                    drop_cnt += 1
                    if drop_cnt >= 3:
                        drop_iter = k
            if drop_iter > 0.0:
                break
    selected_iterations = np.arange(drop_iter, K)

    return selected_iterations


def select_iteration_pareto(log_constants: np.ndarray, comm=None):
    Pareto = ParetoDist(comm=comm)
    Ks = Pareto.pareto_fit(log_constants)
    selected_iterations = np.argwhere(Ks <= 0.7)

    return selected_iterations
