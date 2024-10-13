import autograd.numpy as np

from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.proposal.utils import hmc_accept_reject


class HMCProposal:
    """Hamiltonian Monte Carlo Proposal

    Propagate samples using a Hamiltonian Monte Carlo (HMC) proposal. HMC propagates
    samples using an approximate simulation of the Hamiltonian dynamics of a system.

    [1] https://mc-stan.org/docs/2_19/reference-manual/hamiltonian-monte-carlo.html

    Attributes:
        dim: Dimensionality of the system.
        target: Target distribution of interest.
        step_size: Step size for the leapfrog integrator.
        num_steps: Number of leapfrog steps to take.
        momentum_proposal: Momentum proposal distribution.
        random_num_steps: Whether or not to use a random number of leapfrog steps.
    """

    def __init__(
        self,
        target,
        momentum_proposal,
        step_size: float,
        num_steps: int,
        rng = np.random.default_rng(),
    ):
        self.target = target
        self.num_steps = num_steps
        self.momentum_proposal = momentum_proposal
        self.integrator = LeapfrogIntegrator(target, step_size, num_steps)
        self.rng = rng

    def propose(self, smc_state):
        x_cond = smc_state.positions
        momenta = self.momentum_proposal.rvs(smc_state.num_particles)
        if self.target.dim == 1:
            momenta = momenta[:, np.newaxis]
        smc_state.momenta = momenta
        grad_x = smc_state.log_pdf_grads

        x_prime, momenta_prime, grad_x_prime = self.integrator.step(x_cond, momenta, grad_x)
        for _ in range(1, self.num_steps):
            x_prime, momenta_prime, grad_x_prime = self.integrator.step(x_prime, momenta_prime, grad_x_prime)

        smc_state.update_samples(x_prime, momenta_prime)

        return smc_state

    def logpdf(self, v):
        """
        Description:
            Calculate the log probability of the forward kernel.

        Args:
            v: Particle velocities.

        Returns:
            log_prob: Log probability of the forward kernel.
        """

        return self.momentum_proposal.logpdf(v)


class HMCProposalAcceptReject(HMCProposal):
    def __init__(
        self,
        target,
        momentum_proposal,
        step_size: float,
        num_steps: int,
        rng = np.random.default_rng(),
    ):
        super().__init__(target, momentum_proposal, step_size, num_steps, rng)

    def propose(self, smc_state):
        smc_state = super().propose(smc_state)

        accepted = hmc_accept_reject(
            self.target.logpdf,
            smc_state.positions_old,
            smc_state.positions,
            smc_state.momenta_old,
            smc_state.momenta,
            phi=smc_state.phi,
            rng=self.rng,
        )

        smc_state.positions = np.where(accepted[:, np.newaxis], smc_state.positions, smc_state.positions_old)
        smc_state.momenta = np.where(accepted[:, np.newaxis], smc_state.momenta, smc_state.momenta_old)
        smc_state.log_pdfs = np.where(accepted, smc_state.log_pdfs, smc_state.log_pdfs_old)
        smc_state.log_pdf_grads = np.where(accepted[:, np.newaxis], smc_state.log_pdf_grads, smc_state.log_pdf_grads_old)

        return smc_state
