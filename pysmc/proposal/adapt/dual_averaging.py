import autograd.numpy as np


def adapt(x, step_size, t, gamma=0.05, t0=10, kappa=0.75):
    """
    Adapt the step size of the leapfrog integrator using dual averaging.

    Args:
        x: Set of samples.
        step_size: Current step size.
        t: Current iteration.
        gamma: Controls the rate at which the step size is adapted.
        t0: Controls the start of the adaptation.
        kappa: Controls the rate at which the step size is adapted.

    Returns:
        Adapted step size.
    """

    mu = np.log(10 * step_size)
    step_size = np.exp(mu - np.sqrt(t) / gamma * x)

    return step_size
