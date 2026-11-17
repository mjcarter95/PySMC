from pysmc.executor.sequential import SequentialExecutor
from pysmc.importance_sampling import normalise_weights
from pysmc.lkernel.asymptotic_lkernel import AsymptoticLKernel
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel
from pysmc.proposal.rw import UnadjustedRWProposal


class WeightUpdater:
    def __init__(self, target, proposal, lkernel, executor=None):
        if executor is None:
            executor = SequentialExecutor()
        self.target = target
        self.proposal = proposal
        self.lkernel = lkernel
        self.executor = executor

    def asymptotic_kernel_update(self, smc_state):
        if smc_state.phi == smc_state.phi_old:
            """ No tempering, weights stay fixed
            """
            return smc_state

        # Reweight the current particles from pi_{phi_old} to pi_{phi}. This must run before the
        # particles are moved by a kernel targeting pi_{phi}.
        new_log_weights = (
            smc_state.log_weights
            + smc_state.target.logpdf(smc_state.positions, phi=smc_state.phi)
            - smc_state.target.logpdf(smc_state.positions, phi=smc_state.phi_old)
        )

        normalised_weights, log_normalising_constant = normalise_weights(
            new_log_weights, self.executor
        )
        smc_state.update_weights(new_log_weights, log_normalising_constant, normalised_weights)

        return smc_state

    def lkernel_update(self, smc_state):
        """Log densities of the L-kernel and the forward proposal for the latest move."""
        if isinstance(self.proposal, UnadjustedRWProposal):
            lkernel_lpdf = self.lkernel.calculate_rw(smc_state)
        else:
            lkernel_lpdf = self.lkernel.calculate_hmc(smc_state)
        proposal_lpdf = self.proposal.logpdf(smc_state)

        return lkernel_lpdf, proposal_lpdf

    def update(self, smc_state):
        if isinstance(self.lkernel, AsymptoticLKernel):
            return self.asymptotic_kernel_update(smc_state)
        elif isinstance(self.lkernel, (ForwardLKernel, GaussianApproxLKernel)):
            lkernel_lpdf, proposal_lpdf = self.lkernel_update(smc_state)

        new_log_weights = (
            smc_state.log_weights
            + smc_state.log_pdfs
            - smc_state.log_pdfs_old
            + (lkernel_lpdf - proposal_lpdf)
        )

        normalised_weights, log_normalising_constant = normalise_weights(
            new_log_weights, self.executor
        )
        smc_state.update_weights(new_log_weights, log_normalising_constant, normalised_weights)

        return smc_state
