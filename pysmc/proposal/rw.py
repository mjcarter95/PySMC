import autograd.numpy as np

from pysmc.proposal.base import ProposalBase
from pysmc.proposal.utils import (
    DiagonalGaussian,
    check_positive,
    draw_rows,
    per_particle,
    rw_accept_reject,
    rw_log_acceptance_ratio,
)
from pysmc.random import Site, as_particle_random
from pysmc.state import SMCState


def _check_variance(variance, dim):
    """Validate a step variance: one positive finite value per dimension."""
    variance = np.asarray(variance, dtype=float)
    if variance.shape != (dim,):
        raise ValueError(
            f"The RW step variance must have one value per dimension, shape ({dim},), got "
            f"{variance.shape}."
        )
    if not np.all(np.isfinite(variance) & (variance > 0)):
        raise ValueError("The RW step variance must be positive and finite.")
    return variance


class UnadjustedRWProposal(ProposalBase):
    """Unadjusted Gaussian random-walk proposal

    Propagate samples with a Gaussian random walk and no accept/reject step. The move does not
    leave the target invariant on its own; use it with an L-kernel that corrects through the
    importance weights. For the Metropolis-adjusted version, see :class:`RWProposal`.

    A particle with scale s moves by a step drawn from N(0, s^2 diag(variance)). The step
    variance starts as ``cov`` in every dimension (or ``cov[i]`` in dimension i, for a vector);
    adaptation schemes change it with :meth:`set_metric` (for example to the variance of the
    particles) and tune the scale with :meth:`set_scale`.

    Args:
        target: Target distribution of interest.
        cov: Initial step variance: a scalar for every dimension, or one value per dimension.
            (A matrix is reduced to its diagonal.)
        rng: Keyed random numbers: a :class:`~pysmc.random.ParticleRandom`, or a seed or
            Generator for one.
        scale: Step scale s: a positive scalar, or one value per particle on this process.
            Defaults to 1.

    Attributes:
        variance: Step variance of each dimension, before scaling.
        scale: Step scale, a scalar or one value per particle.
        last_proposed_positions: Proposed positions of the latest move, before any
            accept/reject step.
        last_acceptance_probability: Acceptance probability of each particle's latest move (1
            without an accept/reject step).
        last_cost: Target evaluations of each particle's latest move (1).
        last_log_acceptance_ratio: Metropolis-Hastings log acceptance ratio of each particle's
            latest proposed move, whether or not it was then accepted.
        last_divergent: Whether each particle's latest move was divergent: always False, since
            a random-walk move has no trajectory to diverge. Recorded so that every proposal
            has it.
    """

    def __init__(self, target, cov: float = 1.0, rng=None, *, scale=1.0):
        self.target = target  # Target distribution of interest
        self.cov = cov  # Initial step variance
        self.rng = as_particle_random(rng)  # Keyed random numbers (see pysmc.random)
        self.last_draws = None
        self.scale = scale
        self.last_proposed_positions = None
        self.last_acceptance_probability = None
        self.last_cost = None
        self.last_log_acceptance_ratio = None
        self.last_divergent = None

        # Gaussian steps with covariance np.eye(dim) * cov: variance cov in every dimension (or
        # cov[i] in dimension i, for a vector cov)
        self.set_metric(np.diag(np.multiply(np.eye(self.target.dim), self.cov)))

    @property
    def scale(self):
        return self._scale

    @scale.setter
    def scale(self, scale):
        self._scale = check_positive(scale, "scale")

    def set_scale(self, scale):
        """Set the step scale: a positive scalar, or one value per particle on this process."""
        self.scale = scale

    def set_metric(self, variance):
        """Set the step variance of each dimension, before scaling.

        Args:
            variance: One positive value per dimension.
        """
        self.variance = _check_variance(variance, self.target.dim)
        self._dist = DiagonalGaussian(self.variance)

    def _unit_scale(self):
        return np.ndim(self.scale) == 0 and self.scale == 1.0

    def propose(self, smc_state: SMCState) -> SMCState:
        """Move every particle by a Gaussian random-walk step."""

        # Propagate the particles
        num = smc_state.num_particles_local
        self.last_draws = self.rng.draws(smc_state.particle_ids)
        x_proposed = self.rvs(num, smc_state.positions, self.last_draws)
        self.last_proposed_positions = x_proposed.copy()

        # Return updated SMC state. With no accept/reject step, every move is taken.
        smc_state.update_samples(x_proposed, np.zeros_like(x_proposed))
        smc_state.acceptance_rate = np.ones(num)
        self.last_acceptance_probability = np.ones(num)
        self.last_cost = np.ones(num, dtype=int)
        self.last_divergent = np.zeros(num, dtype=bool)
        self.last_log_acceptance_ratio = rw_log_acceptance_ratio(
            smc_state, self.logpdf(smc_state), self.reverse_logpdf(smc_state)
        )

        return smc_state

    def rvs(self, N, x_cond, draws=None):
        """Random-walk steps from the ``N`` rows of ``x_cond``, drawn from ``draws`` (by default
        the next draw event, for particle ids 0 .. N - 1)."""
        if draws is None:
            draws = self.rng.draws(np.arange(N))
        steps = draw_rows(self._dist, draws, Site.RW_STEP, self.target.dim)
        if not self._unit_scale():
            steps = steps * per_particle(self.scale, N, "scale")[:, None]
        return x_cond + steps

    def _step_logpdf(self, steps):
        """Log density of each row of ``steps`` under its particle's N(0, s^2 diag(variance))."""
        if self._unit_scale():
            return self._dist.logpdf(steps)
        scale = per_particle(self.scale, len(steps), "scale").astype(float)
        return self._dist.logpdf(steps / scale[:, None]) - self.target.dim * np.log(scale)

    def logpdf(self, smc_state):
        """Log density of the forward kernel for the latest move, log q(x' | x)."""

        return self._step_logpdf(smc_state.positions - smc_state.positions_old)

    def reverse_logpdf(self, smc_state):
        """Log density of the reverse move, log q(x | x'), from ``positions`` back to
        ``positions_old``."""
        return self._step_logpdf(smc_state.positions_old - smc_state.positions)


class RWProposal(UnadjustedRWProposal):
    """Gaussian random-walk proposal with a Metropolis accept/reject step.

    Accepts or rejects each random-walk move so that it leaves pi_phi invariant. Use it as an
    MCMC kernel, e.g. with the asymptotic L-kernel. ``last_proposed_positions`` holds the
    proposed positions, before the accept/reject step, and ``last_acceptance_probability`` the
    Metropolis-Hastings acceptance probabilities.
    """

    def propose(self, smc_state: SMCState) -> SMCState:
        """Move every particle by a random-walk step, then accept or reject it."""

        smc_state = super().propose(smc_state)

        accepted, probability = rw_accept_reject(
            smc_state,
            self.logpdf(smc_state),
            self.reverse_logpdf(smc_state),
            self.last_draws,
            return_probability=True,
        )

        smc_state.positions = np.where(
            accepted[:, np.newaxis], smc_state.positions, smc_state.positions_old
        )
        smc_state.log_pdfs = np.where(accepted, smc_state.log_pdfs, smc_state.log_pdfs_old)
        smc_state.acceptance_rate = accepted.astype(float)
        self.last_acceptance_probability = probability

        return smc_state
