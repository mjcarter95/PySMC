import autograd.numpy as np

from pysmc.proposal.base import ProposalBase
from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.proposal.utils import hmc_accept_reject


class UnadjustedHMCProposal(ProposalBase):
    """Unadjusted Hamiltonian Monte Carlo proposal

    Propagate samples by simulating Hamiltonian dynamics with the leapfrog integrator, with no
    accept/reject step. The move does not leave the target invariant on its own; use it with an
    L-kernel that corrects through the importance weights (e.g. the forward or Gaussian
    approximation L-kernel). For the Metropolis-adjusted version, see :class:`HMCProposal`.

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
        rng=None,
    ):
        if rng is None:
            rng = np.random.default_rng()
        self.target = target
        self.num_steps = num_steps
        self.momentum_proposal = momentum_proposal
        self.integrator = LeapfrogIntegrator(target, step_size)
        self.rng = rng

    def propose(self, smc_state):
        positions = smc_state.positions.copy()
        momenta = self.momentum_proposal.rvs(smc_state.num_particles_local, random_state=self.rng)
        if self.target.dim == 1:
            momenta = momenta[:, np.newaxis]
        smc_state.momenta = momenta.copy()
        # Every leapfrog step uses the gradient at the current temperature, so the trajectory is
        # reversible for pi_phi.
        grad_x = self.target.logpdfgrad(positions, phi=smc_state.phi)

        for _ in range(0, self.num_steps):
            positions, momenta, grad_x = self.integrator.step(
                positions, momenta, grad_x, phi=smc_state.phi
            )

        smc_state.update_samples(positions, momenta)

        return smc_state

    def logpdf(self, smc_state):
        """Log density of the forward kernel for the latest move: log N(r0; 0, M).

        The move is deterministic given the starting momentum r0, so its density is that of r0.
        ``propose`` writes r0 into ``smc_state.momenta`` before calling ``update_samples``, which
        moves it into ``momenta_old`` and stores the end-of-trajectory momentum r' in
        ``momenta``. The forward L-kernel evaluates log N(-r'; 0, M) from ``momenta``.

        Args:
            smc_state: State after ``propose``.

        Returns:
            Log density of r0 under the momentum distribution, one value per particle.
        """

        return self.momentum_proposal.logpdf(smc_state.momenta_old)


class HMCProposal(UnadjustedHMCProposal):
    """Hamiltonian Monte Carlo proposal with a Metropolis accept/reject step.

    Runs the unadjusted leapfrog trajectory and then accepts or rejects it, so the move leaves
    pi_phi invariant. Use it as an MCMC kernel, e.g. with the asymptotic L-kernel.
    """

    def __init__(
        self,
        target,
        momentum_proposal,
        step_size: float,
        num_steps: int,
        rng=None,
    ):
        if rng is None:
            rng = np.random.default_rng()
        super().__init__(target, momentum_proposal, step_size, num_steps, rng)

    def propose(self, smc_state):
        smc_state = super().propose(smc_state)

        accepted = hmc_accept_reject(smc_state, rng=self.rng)

        smc_state.positions = np.where(
            accepted[:, np.newaxis], smc_state.positions, smc_state.positions_old
        )
        smc_state.momenta = np.where(
            accepted[:, np.newaxis], smc_state.momenta, smc_state.momenta_old
        )
        smc_state.log_pdfs = np.where(accepted, smc_state.log_pdfs, smc_state.log_pdfs_old)
        smc_state.log_pdf_grads = np.where(
            accepted[:, np.newaxis], smc_state.log_pdf_grads, smc_state.log_pdf_grads_old
        )

        return smc_state
