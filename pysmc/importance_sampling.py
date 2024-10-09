import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor
from pysmc.proposal.random_walk import RandomWalkProposal
from pysmc.lkernel.forward_lkernel import ForwardLKernel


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


def estimate_moments(target, smc_state, executor=SequentialExecutor()):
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
        x_constrained = target.constrain(smc_state.positions)
    else:
        x_constrained = smc_state.positions.copy()

    mean = executor.weighted_sum(x_constrained, smc_state.normalised_weights)
    var = executor.weighted_sum(np.square(x_constrained - mean), smc_state.normalised_weights)

    return mean, var


class WeightUpdater:
    def __init__(self, target, proposal, lkernel, executor=SequentialExecutor()):
        self.target = target
        self.proposal = proposal
        self.lkernel = lkernel
        self.executor = executor

    def asymptotic_update(self, old_smc_state, new_smc_state):
        return

    def update(self, old_smc_state, new_smc_state):
        if isinstance(self.lkernel, ForwardLKernel) and isinstance(self.proposal, RandomWalkProposal):
            new_log_weights = (
                old_smc_state.log_weights
                + new_smc_state.log_pdfs
                - old_smc_state.log_pdfs
            )
        else:
            raise NotImplementedError("Unknown L-kernel type")

        normalised_weights, log_normalising_constant = normalise_weights(new_log_weights, self.executor)
        new_smc_state.update_weights(new_log_weights, log_normalising_constant, normalised_weights)

        return new_smc_state
