import autograd.numpy as np

from pysmc.proposal.base import ProposalBase, require_gradients
from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.proposal.utils import check_inv_metric, draw_rows, gaussian_momentum, hmc_accept_reject


class UnadjustedHMCProposal(ProposalBase):
    """Unadjusted Hamiltonian Monte Carlo proposal

    Propagate samples by simulating Hamiltonian dynamics with the leapfrog integrator, with no
    accept/reject step. The move does not leave the target invariant on its own; use it with an
    L-kernel that corrects through the importance weights (e.g. the forward or Gaussian
    approximation L-kernel). For the Metropolis-adjusted version, see :class:`HMCProposal`.

    [1] https://mc-stan.org/docs/2_19/reference-manual/hamiltonian-monte-carlo.html

    The metric M is diagonal. The leapfrog dynamics, the momentum distribution N(0, M) and, in
    :class:`HMCProposal`, the accept/reject kinetic energy (1/2) r^T M^-1 r all use it.

    Args:
        target: Target distribution of interest.
        step_size: Step size for the leapfrog integrator.
        num_steps: Number of leapfrog steps to take.
        inv_metric: Diagonal of the inverse metric M^-1, one value per dimension. Defaults to
            the identity.
        rng: Random number generator.

    Attributes:
        inv_metric: Diagonal of M^-1. Change it with :meth:`set_metric`.
        momentum_proposal: Momentum distribution N(0, M), set from ``inv_metric``.
        integrator: Leapfrog integrator using M^-1.
    """

    uses_gradients = True

    def __init__(
        self,
        target,
        step_size: float,
        num_steps: int,
        *,
        inv_metric=None,
        rng=None,
    ):
        require_gradients(target, type(self).__name__)
        if rng is None:
            rng = np.random.default_rng()
        self.target = target
        self.num_steps = num_steps
        self.integrator = LeapfrogIntegrator(target, step_size)
        self.rng = rng
        self.set_metric(np.ones(target.dim) if inv_metric is None else inv_metric)

    def set_metric(self, inv_metric):
        """Set the diagonal inverse metric M^-1 and the matching momentum distribution N(0, M).

        The integrator, the accept/reject kinetic energy (1/2) r^T M^-1 r and the momentum
        distribution must use the same M, so they are always updated together.

        Args:
            inv_metric: Diagonal of M^-1, one value per dimension.
        """
        self.inv_metric = check_inv_metric(inv_metric, self.target.dim)
        self.integrator.inverse_mass_matrix = np.diag(self.inv_metric)
        self.momentum_proposal = gaussian_momentum(self.inv_metric)

    def propose(self, smc_state):
        positions = smc_state.positions.copy()
        momenta = draw_rows(
            self.momentum_proposal, smc_state.num_particles_local, self.target.dim, self.rng
        )
        smc_state.momenta = momenta.copy()
        # Every leapfrog step uses the gradient at the current temperature, so the trajectory is
        # reversible for pi_phi.
        grad_x = self.target.logpdfgrad(positions, phi=smc_state.phi)

        for _ in range(0, self.num_steps):
            positions, momenta, grad_x = self.integrator.step(
                positions, momenta, grad_x, phi=smc_state.phi
            )

        smc_state.update_samples(positions, momenta, log_pdf_grads=grad_x)
        # With no accept/reject step, every move is taken.
        smc_state.acceptance_rate = np.ones(smc_state.num_particles_local)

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

    def propose(self, smc_state):
        smc_state = super().propose(smc_state)

        accepted = hmc_accept_reject(smc_state, inv_metric=self.inv_metric, rng=self.rng)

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
        smc_state.acceptance_rate = accepted.astype(float)

        return smc_state
