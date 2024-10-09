import autograd.numpy as np


def normalise_weights(log_weights, executor):
    """
    Description:
        Normalise the log weights to avoid numerical underflow.

    Args:
        log_weights: Unnormalised log weights.

    Returns:
        normalised_log_weights: Normalised log weights.
    """

    indices = np.isfinite(log_weights)
    log_normalising_constant = executor.logsumexp(log_weights[indices])
    normalised_log_weights = np.exp(log_weights - log_normalising_constant)

    return normalised_log_weights, log_normalising_constant


def estimate_moments(target, smc_state, executor):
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

    mean = executor.weighted_sum(x_constrained, smc_state.normalised_weights)
    var = executor.weighted_sum(np.square(x_constrained - mean), smc_state.normalised_weights)

    return mean, var
