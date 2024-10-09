import autograd.numpy as np

from scipy.special import logsumexp


def normalise_weights(log_weights):
    """
    Description:
        Normalise the log weights to avoid numerical underflow.

    Args:
        log_weights: Unnormalised log weights.

    Returns:
        normalised_log_weights: Normalised log weights.
    """

    indices = np.isfinite(log_weights)
    normalising_constant = logsumexp(log_weights[indices])
    normalised_log_weights = log_weights - normalising_constant

    return normalised_log_weights, normalising_constant


def estimate_moments(target, smc_state):
    """
    Description:
        Importance sampling estimate of the mean and variance of the
        target distribution.

    Args:
        x: Particle positions.
        wn: Normalised importance weights.

    Returns:
        mean_estimate: Estimated mean of the target distribution.
        variance_estimate: Estimated variance of the target distribution.
    """

    if hasattr(target, "constrain"):
        x_constrained = target.constrain(smc_state.particles)
    else:
        x_constrained = smc_state.particles.copy()

    mean = smc_state.normalised_weights.T @ x_constrained
    var = smc_state.normalised_weights.T @ np.square(x_constrained - mean)

    return mean, var
