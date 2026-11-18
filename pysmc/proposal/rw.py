import autograd.numpy as np
from scipy.stats import multivariate_normal

from pysmc.proposal.base import ProposalBase
from pysmc.proposal.utils import rw_accept_reject
from pysmc.state import SMCState


class UnadjustedRWProposal(ProposalBase):
    """Unadjusted Gaussian random-walk proposal

    Propagate samples with a Gaussian random walk and no accept/reject step. The move does not
    leave the target invariant on its own; use it with an L-kernel that corrects through the
    importance weights. For the Metropolis-adjusted version, see :class:`RWProposal`.

    Attributes:
        D: Dimensionality of the system.
        target: Target distribution of interest.
    """

    def __init__(self, target, cov: float = 1.0, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        self.target = target  # Target distribution of interest
        self.cov = cov  # Covariance of the Gaussian noise
        self.rng = rng  # Random number generator

        _cov_matrix = np.multiply(np.eye(self.target.dim), self.cov)

        self._dist = multivariate_normal(np.zeros(self.target.dim), _cov_matrix, seed=self.rng)

    def propose(self, smc_state: SMCState) -> SMCState:
        """
        Description:
            Propogate a set of samples using Gaussian random walk.

        Args:
            x_cond: Current particle positions.
            N: Number of particles to sample.

        Returns:
            x_prime: Updated particle positions.
        """

        # Propagate the particles
        x_proposed = self.rvs(smc_state.num_particles_local, smc_state.positions)

        # Return updated SMC state. With no accept/reject step, every move is taken.
        smc_state.update_samples(x_proposed, np.zeros_like(x_proposed))
        smc_state.acceptance_rate = np.ones(smc_state.num_particles_local)

        return smc_state

    def rvs(self, N, x_cond):
        rnd_values = self._dist.rvs(N)
        if self.target.dim == 1:
            rnd_values = rnd_values[:, np.newaxis]

        return x_cond + rnd_values

    def logpdf(self, smc_state):
        """
        Description:
            Calculate the log probability of the forward kernel.

        Args:
            x: Current particle positions.
            x_new: New particle positions.

        Returns:
            log_prob: Log probability of the forward kernel.
        """

        return self._dist.logpdf(smc_state.positions - smc_state.positions_old)

    def reverse_logpdf(self, smc_state):
        """Log density of the reverse move, log q(x | x'), from ``positions`` back to
        ``positions_old``."""
        return self._dist.logpdf(smc_state.positions_old - smc_state.positions)


class RWProposal(UnadjustedRWProposal):
    """Gaussian random-walk proposal with a Metropolis accept/reject step.

    Accepts or rejects each random-walk move so that it leaves pi_phi invariant. Use it as an
    MCMC kernel, e.g. with the asymptotic L-kernel.
    """

    def __init__(self, target, cov: float = 1.0, rng=None):
        if rng is None:
            rng = np.random.default_rng()
        super().__init__(target, cov, rng)

    def propose(self, smc_state: SMCState) -> SMCState:
        """
        Description:
            Propogate a set of samples using Gaussian random walk.

        Args:
            x_cond: Current particle positions.
            N: Number of particles to sample.

        Returns:
            x_prime: Updated particle positions.
        """

        smc_state = super().propose(smc_state)

        accepted = rw_accept_reject(
            smc_state, self.logpdf(smc_state), self.reverse_logpdf(smc_state), rng=self.rng
        )

        smc_state.positions = np.where(
            accepted[:, np.newaxis], smc_state.positions, smc_state.positions_old
        )
        smc_state.log_pdfs = np.where(accepted, smc_state.log_pdfs, smc_state.log_pdfs_old)
        smc_state.acceptance_rate = accepted.astype(float)

        return smc_state
