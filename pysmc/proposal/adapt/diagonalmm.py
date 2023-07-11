import autograd.numpy as np


def adapt(x, step_size):
    """ 
    Adapt the step size of the leapfrog integrator using the diagonal
    mass matrix of the set of samples `x`.

    Args:
        x: Set of samples.

    Returns:
        Adapted step size.
    """
    
    cov = np.cov(np.transpose(x))
    scale = 1 / np.sqrt(np.diag(cov))

    return step_size * scale
