import autograd.numpy as np

from pysmc.proposal.base import ProposalBase, require_gradients, stored_gradients
from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.proposal.utils import (
    check_divergence_threshold,
    check_inv_metric,
    check_jitter,
    check_positive,
    draw_rows,
    gaussian_momentum,
    hmc_accept_reject,
    hmc_log_acceptance_ratio,
    jitter_step_size,
    per_particle,
)


def _check_step_size(step_size):
    """Validate a step size: a positive finite scalar, or a 1-D array of them."""
    return check_positive(step_size, "step_size")


def _check_num_steps(num_steps):
    """Validate a number of steps: an integer of at least 1, or a 1-D array of them."""
    values = np.asarray(num_steps)
    if (
        values.dtype.kind not in "iu"  # integers only (not bool, not float)
        or values.ndim > 1
        or values.size == 0
        or np.any(values < 1)
    ):
        raise ValueError(
            "num_steps must be an integer of at least 1 or a 1-D array of them, one per "
            f"particle, got {num_steps!r}."
        )
    return int(values) if values.ndim == 0 else values.astype(int)


class UnadjustedHMCProposal(ProposalBase):
    """Unadjusted Hamiltonian Monte Carlo proposal

    Propagate samples by simulating Hamiltonian dynamics with the leapfrog integrator, with no
    accept/reject step. The move does not leave the target invariant on its own; use it with an
    L-kernel that corrects through the importance weights (e.g. the forward or Gaussian
    approximation L-kernel). For the Metropolis-adjusted version, see :class:`HMCProposal`.

    [1] https://mc-stan.org/docs/2_19/reference-manual/hamiltonian-monte-carlo.html

    The metric M is diagonal. The leapfrog dynamics, the momentum distribution N(0, M) and, in
    :class:`HMCProposal`, the accept/reject kinetic energy (1/2) r^T M^-1 r all use it.

    Each particle can have its own step size and number of leapfrog steps, and both can be
    jittered at every move. With jitter j, a particle with step size e and L steps moves with
    step size e * U(1 - j, 1 + j) and a number of steps drawn uniformly from the integers in
    [ceil((1 - j) L), L] (at least 1). The jitter is drawn independently of the particles' state,
    so with an accept/reject step each move still leaves the target invariant, and without one
    the forward L-kernel weight is unchanged: the jittered values are auxiliary variables with
    the same distribution in the forward and reverse moves, and their density cancels.

    Args:
        target: Target distribution of interest.
        step_size: Step size for the leapfrog integrator: a scalar, or one value per particle
            on this process.
        num_steps: Number of leapfrog steps: an integer, or one value per particle on this
            process.
        inv_metric: Diagonal of the inverse metric M^-1, one value per dimension. Defaults to
            the identity.
        step_size_jitter: Fraction j in [0, 1) by which to jitter the step size at every move.
            Defaults to 0 (no jitter).
        num_steps_jitter: Fraction j in [0, 1) by which to jitter the number of steps at every
            move. Defaults to 0 (no jitter).
        divergence_threshold: Largest energy error abs(H(x', r') - H(x, r)) of a trajectory
            before its move counts as divergent. Defaults to 1000, as for multinomial NUTS and
            in Stan.
        rng: Random number generator.

    Attributes:
        step_size: Step size, a scalar or one value per particle. Change it with
            :meth:`set_step_size` (or by assigning it; both validate).
        num_steps: Number of leapfrog steps, an integer or one value per particle. Change it
            with :meth:`set_num_steps` (or by assigning it).
        inv_metric: Diagonal of M^-1. Change it with :meth:`set_metric`.
        momentum_proposal: Momentum distribution N(0, M), set from ``inv_metric``.
        integrator: Leapfrog integrator using M^-1.
        last_step_size: Step size of each particle in the latest move, after jitter.
        last_num_steps: Number of leapfrog steps of each particle in the latest move, after
            jitter.
        last_proposed_positions: End of each particle's latest trajectory, before any
            accept/reject step.
        last_acceptance_probability: Acceptance probability of each particle's latest move (1
            without an accept/reject step).
        last_cost: Gradient evaluations of each particle's latest move: its number of leapfrog
            steps.
        last_log_acceptance_ratio: Log acceptance ratio H(x, r) - H(x', r') of each particle's
            latest trajectory, whether or not it was then accepted.
        last_divergent: Whether each particle's latest move was divergent: the end of its
            trajectory has a non-finite position, log density or momentum, or its energy error
            abs(H(x', r') - H(x, r)) exceeds ``divergence_threshold``. This is recorded with and
            without the accept/reject step. With it, a non-finite end is rejected, and so (in
            effect) is an energy error that lowers the joint density by more than the threshold;
            without it, a non-finite end gets zero weight.

    A high rate of divergent moves in the final iterations means the step size is too large for
    part of the target, the metric is a poor match to it, or a region (such as a funnel's neck)
    can't be explored at this step size. Try a smaller step size, adapting the metric, or a
    reparameterisation. Divergences early in a run, from particles that start far from where the
    step size and metric suit, are expected. A divergent trajectory overflows to inf and NaN; the
    floating-point warnings from that are silenced, while those from the target's own code are
    not.

    Per-particle values are indexed by the particles on this process. A sampler or adaptation
    scheme that sets them is responsible for moving them with their particles when the
    particles are resampled (see ``ResamplingBase.resample_if_required(state, *arrays)``).
    """

    uses_gradients = True

    def __init__(
        self,
        target,
        step_size,
        num_steps,
        *,
        inv_metric=None,
        step_size_jitter: float = 0.0,
        num_steps_jitter: float = 0.0,
        divergence_threshold: float = 1000.0,
        rng=None,
    ):
        require_gradients(target, type(self).__name__)
        if rng is None:
            rng = np.random.default_rng()
        self.target = target
        self.step_size = step_size
        self.num_steps = num_steps
        self.step_size_jitter = check_jitter(step_size_jitter, "step_size_jitter")
        self.num_steps_jitter = check_jitter(num_steps_jitter, "num_steps_jitter")
        self.divergence_threshold = check_divergence_threshold(divergence_threshold)
        self.integrator = LeapfrogIntegrator(target)
        self.rng = rng
        self.last_step_size = None
        self.last_num_steps = None
        self.last_proposed_positions = None
        self.last_acceptance_probability = None
        self.last_cost = None
        self.last_log_acceptance_ratio = None
        self.last_divergent = None
        self.set_metric(np.ones(target.dim) if inv_metric is None else inv_metric)

    @property
    def step_size(self):
        return self._step_size

    @step_size.setter
    def step_size(self, step_size):
        self._step_size = _check_step_size(step_size)

    @property
    def num_steps(self):
        return self._num_steps

    @num_steps.setter
    def num_steps(self, num_steps):
        self._num_steps = _check_num_steps(num_steps)

    def set_step_size(self, step_size):
        """Set the step size: a positive scalar, or one value per particle on this process."""
        self.step_size = step_size

    def set_num_steps(self, num_steps):
        """Set the number of leapfrog steps: an integer of at least 1, or one per particle."""
        self.num_steps = num_steps

    def set_metric(self, inv_metric):
        """Set the diagonal inverse metric M^-1 and the matching momentum distribution N(0, M).

        The integrator, the accept/reject kinetic energy (1/2) r^T M^-1 r and the momentum
        distribution must use the same M, so they are always updated together.

        Args:
            inv_metric: Diagonal of M^-1, one value per dimension.
        """
        self.inv_metric = check_inv_metric(inv_metric, self.target.dim)
        self.integrator.set_metric(self.inv_metric)
        self.momentum_proposal = gaussian_momentum(self.inv_metric)

    def draw_moves(self, num):
        """Step size and number of steps of each of ``num`` particles for one move, with jitter.

        Draws nothing from the random number generator when both jitters are 0.
        """
        step_size = per_particle(self.step_size, num, "step_size").astype(float)
        num_steps = per_particle(self.num_steps, num, "num_steps").astype(int)
        step_size = jitter_step_size(step_size, self.step_size_jitter, self.rng)
        if self.num_steps_jitter > 0:
            low = np.maximum(1, np.ceil((1 - self.num_steps_jitter) * num_steps)).astype(int)
            num_steps = self.rng.integers(low, num_steps + 1)
        return step_size, num_steps

    def propose(self, smc_state):
        num = smc_state.num_particles_local
        positions = smc_state.positions.copy()
        momenta = draw_rows(self.momentum_proposal, num, self.target.dim, self.rng)
        smc_state.momenta = momenta.copy()
        step_size, num_steps = self.draw_moves(num)
        self.last_step_size, self.last_num_steps = step_size, num_steps

        # Every leapfrog step uses the gradient at the current temperature, so the trajectory is
        # reversible for pi_phi. The state holds it at the start (see stored_gradients).
        grad_x = stored_gradients(smc_state, type(self).__name__)
        log_pdfs = np.full(num, np.nan)

        # Run the longest trajectory; each particle stops after its own number of steps, and
        # only the particles still moving are evaluated. The log density is evaluated with the
        # gradient on each particle's last step.
        for t in range(int(num_steps.max())):
            moving = num_steps > t
            last = num_steps == t + 1
            if moving.all():
                positions, momenta, grad_x, lp = self.integrator.step(
                    positions, momenta, grad_x, step_size, phi=smc_state.phi, log_pdf=last
                )
                log_pdfs[last] = lp[last]
            else:
                a = np.flatnonzero(moving)
                x_a, r_a, g_a, lp_a = self.integrator.step(
                    positions[a],
                    momenta[a],
                    grad_x[a],
                    step_size[a],
                    phi=smc_state.phi,
                    log_pdf=last[a],
                )
                positions[a], momenta[a], grad_x[a] = x_a, r_a, g_a
                log_pdfs[a[last[a]]] = lp_a[last[a]]

        smc_state.update_samples(positions, momenta, log_pdfs=log_pdfs, log_pdf_grads=grad_x)
        # With no accept/reject step, every move is taken.
        smc_state.acceptance_rate = np.ones(num)
        self.last_proposed_positions = positions.copy()
        self.last_acceptance_probability = np.ones(num)
        self.last_cost = np.array(num_steps, dtype=int)
        self.last_log_acceptance_ratio = hmc_log_acceptance_ratio(smc_state, self.inv_metric)
        self.last_divergent = self._divergent(smc_state, self.last_log_acceptance_ratio)

        return smc_state

    def acceptance_statistic(self):
        """Acceptance statistic of each particle's latest move, for step-size adaptation.

        min(1, exp(H(x, r) - H(x', r'))) of the latest trajectory: the probability with which an
        accept/reject step would take it, whether or not this proposal has one. It is what dual
        averaging targets (Stan's ``accept_stat__`` for static HMC). A divergent trajectory, whose
        energy change is NaN, scores 0.
        """
        if self.last_log_acceptance_ratio is None:
            raise RuntimeError("acceptance_statistic needs a move: call propose first.")
        with np.errstate(over="ignore", invalid="ignore"):
            statistic = np.minimum(1.0, np.exp(self.last_log_acceptance_ratio))
        return np.nan_to_num(statistic, nan=0.0)

    def _divergent(self, smc_state, log_acceptance_ratio):
        """Whether each trajectory, ending at the state's positions, momenta and log densities,
        diverged: a non-finite end, or an energy error above ``divergence_threshold``."""
        finite_end = (
            np.all(np.isfinite(smc_state.positions), axis=1)
            & np.all(np.isfinite(smc_state.momenta), axis=1)
            & np.isfinite(smc_state.log_pdfs)
        )
        # NaN energy errors fail the comparison, so they count as divergent too
        return ~(finite_end & (np.abs(log_acceptance_ratio) <= self.divergence_threshold))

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

        accepted, probability = hmc_accept_reject(
            smc_state, inv_metric=self.inv_metric, rng=self.rng, return_probability=True
        )
        self.last_acceptance_probability = probability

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
