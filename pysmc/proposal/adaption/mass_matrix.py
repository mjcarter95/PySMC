import autograd.numpy as np


def inv_diagonal_cov(x):
    """
    Approximates the mass matrix as the inverse of the diagonal covariance matrix,
    calculated using the latest sample set.

    Args:
        x: (n, d) array

    Returns:
        mass matrix: (d, d) array

    """

    cov = np.var(x, axis=0)
    mm = np.diag(1.0 / cov)

    # Ensure no non-zero elements
    mm[mm < 1e-16] = 1e-16

    return np.diag(mm)
