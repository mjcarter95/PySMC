import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor
from pysmc.proposal.rw import RWProposal, RWProposalAcceptReject
from pysmc.lkernel.asymptotic_lkernel import AsymptoticLKernel
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel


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

    def forward_kernel_update(self, smc_state):
        if isinstance(self.proposal, RWProposal) or isinstance(self.proposal, RWProposalAcceptReject):
            lkernel_lpdf = 1.0
            proposal_lpdf = 1.0
        else:
            lkernel_lpdf = self.lkernel.calculate_hmc(smc_state.momenta)
            proposal_lpdf = self.proposal.logpdf(smc_state.momenta)

        return lkernel_lpdf, proposal_lpdf

    def gaussian_kernel_update(self, smc_state):
        if isinstance(self.proposal, RWProposal) or isinstance(self.proposal, RWProposalAcceptReject):
            lkernel_lpdf = self.lkernel.calculate_rw(smc_state.positions_old, smc_state.positions)
            proposal_lpdf = self.proposal.logpdf(smc_state.positions_old, smc_state.positions)
        else:
            lkernel_lpdf = self.lkernel.calculate_hmc(smc_state.momenta, smc_state.positions)
            proposal_lpdf = self.proposal.logpdf(smc_state.momenta)
    
        return lkernel_lpdf, proposal_lpdf

    def update(self, smc_state):
        if isinstance(self.lkernel, AsymptoticLKernel):
            return smc_state
        elif isinstance(self.lkernel, ForwardLKernel):
            lkernel_lpdf, proposal_lpdf = self.forward_kernel_update(smc_state)
        elif isinstance(self.lkernel, GaussianApproxLKernel):
            lkernel_lpdf, proposal_lpdf = self.gaussian_kernel_update(smc_state)

        new_log_weights = (
            smc_state.log_weights
            + smc_state.log_pdfs
            - smc_state.log_pdfs_old
            + lkernel_lpdf
            - proposal_lpdf
        )

        normalised_weights, log_normalising_constant = normalise_weights(new_log_weights, self.executor)
        smc_state.update_weights(new_log_weights, log_normalising_constant, normalised_weights)

        return smc_state
