import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor


def normalise_weights(log_weights, executor=SequentialExecutor()):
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
    normalised_weights = np.exp(log_weights - log_normalising_constant)

    return normalised_weights, log_normalising_constant


def estimate_moments(smc_state, executor=SequentialExecutor()):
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

    if hasattr(smc_state.target, "constrain"):
        x_constrained = smc_state.target.constrain(smc_state.positions)
    else:
        x_constrained = smc_state.positions.copy()

    mean = executor.weighted_sum(x_constrained, smc_state.normalised_weights)
    var = executor.weighted_sum(np.square(x_constrained - mean), smc_state.normalised_weights)

    return mean, var
