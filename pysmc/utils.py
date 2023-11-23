import autograd.numpy as np
from scipy.special import logsumexp

try:
    from mpi4py import MPI

    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False


def LSE(xmem, ymem, dt):
    """
    From https://github.com/UoL-SignalProcessingGroup/SMCComponents/blob/main/smccomponents/utils.py
    """
    x = np.frombuffer(xmem, dtype='d')
    y = np.frombuffer(ymem, dtype='d')
    y[:] = logsumexp(np.hstack((x, y)))


def log_sum_exp(array):
    """
    From https://github.com/UoL-SignalProcessingGroup/SMCComponents/blob/main/smccomponents/utils.py
    """
    op = MPI.Op.Create(LSE, commute=True)
    log_sum = np.zeros_like(1, array.dtype)
    MPI_dtype = MPI._typedict[array.dtype.char]
    leaf_node = np.array([-np.inf]).astype(array.dtype) if len(array) == 0 else logsumexp(array)

    MPI.COMM_WORLD.Allreduce(sendbuf=[leaf_node, MPI_dtype], recvbuf=[log_sum, MPI_dtype], op=op)

    op.Free()

    return log_sum


def mpi_weighted_mean_covar(x, wn, comm):
    loc_n, D = x.shape[0], x.shape[1]

    loc_mean = wn.T @ x    
    mean = comm.allreduce(loc_mean, op=MPI.SUM)

    x_shift = x - mean

    if D == 1:
        loc_covar = wn.T @ np.square(x_shift)
    else:
        loc_covar = np.zeros((D, D))
        for i in range(loc_n):
            xv = x_shift[i][np.newaxis]
            loc_covar += wn[i] * xv.T @ xv

    covar = comm.allreduce(loc_covar, op=MPI.SUM)

    return mean, covar
