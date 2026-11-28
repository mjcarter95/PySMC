import autograd.numpy as np

from pysmc.proposal.base import ProposalBase, require_gradients, stored_gradients
from pysmc.proposal.integrator.leapfrog import LeapfrogIntegrator
from pysmc.proposal.utils import (
    check_divergence_threshold,
    check_inv_metric,
    check_jitter,
    draw_rows,
    gaussian_momentum,
    hmc_log_acceptance_ratio,
    jitter_step_size,
)
from pysmc.random import Site, as_particle_random

#: Default maximum tree depth, as in Stan: the trajectory doubles at most this many times, so it
#: has at most ``2 ** MAX_TREE_DEPTH - 1`` leapfrog steps.
MAX_TREE_DEPTH = 10


class SliceSelection:
    """Slice-sampling point selection of Hoffman & Gelman (2014), Algorithm 3.

    A selection rule gives every trajectory point a log-weight and decides when the trajectory
    diverges. Each subtree's point is drawn in proportion to the weights (by reservoir sampling).
    The start point has log-weight 0, so a rule measures weights relative to it.

    The tree building calls a rule's methods on a batch of particles:

    - :meth:`reference`, once per move, from the joint log density at the start;
    - :meth:`leaf`, at every new trajectory point;
    - :meth:`take_subtree`, after each doubling, to choose between the point selected so far and
      the new subtree's. By default this is biased progressive sampling.

    Here the weight is 1 for a point inside the slice, {joint > log u} with
    log u = joint0 - Exp(1), and 0 outside it.

    A point diverges if its joint log density is ``divergence_threshold`` or more below the slice
    level, or if it is NaN.

    Args:
        divergence_threshold: A point diverges if its joint log density is this far or more
            below the slice level. Defaults to 100.
    """

    def __init__(self, divergence_threshold=100.0):
        self.divergence_threshold = check_divergence_threshold(divergence_threshold)

    def reference(self, joint0, draws):
        """The log slice level, log u = joint0 - Exp(1), one value per particle."""
        return joint0 - draws.exponential(Site.NUTS_SLICE)

    def leaf(self, joint, reference):
        """Return (log_weight, diverged): 0 inside the slice and -inf outside it, and whether the
        joint log density is ``divergence_threshold`` or more below the slice level, or NaN."""
        log_weight = np.where(reference < joint, 0.0, -np.inf)
        diverged = np.isnan(joint) | ((reference - self.divergence_threshold) >= joint)
        return log_weight, diverged

    def take_subtree(self, log_w_subtree, log_w_tree, draws):
        """Biased progressive sampling: take the new subtree's point with probability
        min(1, W_subtree / W_tree), where W are the summed weights."""
        return _take(draws, log_w_subtree, log_w_tree)


class MultinomialSelection(SliceSelection):
    """Multinomial point selection (Betancourt 2017), as in Stan's NUTS.

    Every point is weighted by its joint density relative to the start,
    w = exp(joint - joint0), with no slice variable. A point diverges if its energy error,
    joint0 - joint, exceeds ``divergence_threshold``, or if its joint density is NaN.

    Args:
        divergence_threshold: Largest energy error before a point diverges, Stan's
            ``max_deltaH``. Defaults to 1000, as in Stan.
    """

    def __init__(self, divergence_threshold=1000.0):
        super().__init__(divergence_threshold)

    def reference(self, joint0, draws):
        """The joint log density at the start, joint0."""
        return joint0

    def leaf(self, joint, reference):
        """Return (log_weight, diverged): joint - joint0, or -inf where joint is NaN."""
        log_weight = np.where(np.isnan(joint), -np.inf, joint - reference)
        diverged = np.isnan(joint) | (reference - joint > self.divergence_threshold)
        return log_weight, diverged


class UniformSelection(SliceSelection):
    """Uniform point selection: every point of the trajectory is equally likely.

    Every point has weight 1, there is no slice variable, and between the trajectory so far and
    a new valid subtree the point is drawn in proportion to their numbers of points (uniform,
    not biased, progressive sampling). The selected point is therefore uniform over the final
    trajectory, whatever its energies, so the move does **not** leave the target invariant: it
    is the unadjusted NUTS move, the NUTS analogue of HMC without accept/reject.

    Its use is with an L-kernel. From any point of a trajectory exactly one sequence of
    directions of the same length rebuilds that trajectory (the reversibility NUTS relies on),
    so the move from (x0, r0) to (x', r') has density N(r0; 0, M) 2^-J / abs(T) and the reverse
    move N(r'; 0, M) 2^-J / abs(T), for J doublings and abs(T) points. Leapfrog preserves volume, so
    the forward L-kernel weight pi(x') N(-r'; 0, M) / (pi(x0) N(r0; 0, M)) is exact, as for
    unadjusted HMC. Slice or multinomial selection already accounts for the energy change, so
    with them this weight counts it twice.

    For the same reason a trajectory stops early only at a point where the joint log density is
    not finite: a property of the point alone, so every start in the trajectory stops at it.
    There is no energy-error divergence check, which would depend on the starting point.
    """

    def __init__(self):
        self.divergence_threshold = np.inf

    def reference(self, joint0, draws):
        """No reference: the weights don't depend on the start. Zeros, one per particle."""
        return np.zeros_like(joint0)

    def leaf(self, joint, reference):
        """Return (log_weight, diverged): 0 and False where joint is finite, -inf and True
        where it is not (NaN or infinite)."""
        bad = ~np.isfinite(joint)
        return np.where(bad, -np.inf, 0.0), bad

    def take_subtree(self, log_w_subtree, log_w_tree, draws):
        """Uniform progressive sampling: take the new subtree's point with probability
        n_subtree / (n_tree + n_subtree)."""
        return _take(draws, log_w_subtree, np.logaddexp(log_w_tree, log_w_subtree))


SELECTIONS = {
    "slice": SliceSelection,
    "multinomial": MultinomialSelection,
    "uniform": UniformSelection,
}


#: Largest supported ``max_tree_depth``: the leaves of the last subtree, up to 2 ** 16, key the
#: random draws (see :mod:`pysmc.random`). A trajectory of 2 ** 17 leapfrog steps is far beyond use.
LARGEST_TREE_DEPTH = 17


def _check_max_tree_depth(max_tree_depth):
    if (
        isinstance(max_tree_depth, bool)
        or not isinstance(max_tree_depth, (int, np.integer))
        or not 1 <= max_tree_depth <= LARGEST_TREE_DEPTH
    ):
        raise ValueError(
            f"max_tree_depth must be an integer in [1, {LARGEST_TREE_DEPTH}], got "
            f"{max_tree_depth!r}."
        )
    return int(max_tree_depth)


def _no_u_turn(p_sharp_a, p_sharp_b, rho):
    """Stan's generalised no-U-turn criterion for a stretch of trajectory with momentum sum rho
    and ends with velocities M^-1 p: true while both ends still move along rho.

    It is false where a divergent point has made the momenta non-finite; the overflow and NaN
    warnings from that are silenced.
    """
    with np.errstate(over="ignore", invalid="ignore"):
        return (np.sum(p_sharp_a * rho, axis=1) > 0) & (np.sum(p_sharp_b * rho, axis=1) > 0)


def _make_selection(selection, default="slice"):
    if selection is None:
        return SELECTIONS[default]()
    if isinstance(selection, str):
        if selection not in SELECTIONS:
            raise ValueError(
                f"Unknown selection {selection!r}; choose from {', '.join(SELECTIONS)}, or pass "
                "a selection rule object."
            )
        return SELECTIONS[selection]()
    return selection


def _take(draws, log_weight, log_total):
    """Draw, per particle, whether to take a point with probability
    min(1, exp(log_weight - log_total)); never when log_weight is -inf.

    ``draws`` is bound to the particles, and to the tree depth (``sub``) and leaf (``step``)
    the choice is made at."""
    with np.errstate(invalid="ignore"):
        prob = np.exp(np.minimum(0.0, log_weight - log_total))
    return (log_weight > -np.inf) & (draws.uniform(Site.NUTS_SELECT) < prob)


class UnadjustedNUTSProposal(ProposalBase):
    """No-U-Turn Sampler (NUTS) proposal without the energy correction (unadjusted NUTS).

    Propagate samples with NUTS (Hoffman & Gelman 2014), which builds a leapfrog trajectory by
    repeated doubling until it makes a U-turn, and selects a point from it. By default the point
    is uniform over the trajectory (:class:`UniformSelection`): the move does not leave the
    target invariant, and it is used with an L-kernel that corrects through the importance
    weights (the forward or Gaussian approximation L-kernel), like
    :class:`~pysmc.proposal.UnadjustedHMCProposal`. For the pi-invariant NUTS move (slice or
    multinomial selection), see :class:`NUTSProposal`.

    The tree building follows Stan's NUTS (``base_nuts``): the generalised no-U-turn criterion
    on sums of momenta (Betancourt 2017), checked on every subtree and also across each merge of
    two subtrees; at most ``max_tree_depth`` doublings (``2 ** max_tree_depth - 1`` leapfrog
    steps); and the acceptance statistic averaged over every leapfrog step of the trajectory.
    With ``selection="multinomial"`` the move is Stan's. Uniform selection keeps the same
    trajectories but stops early only at a non-finite point (see :class:`UniformSelection`).

    All particles are moved together, in lockstep: every leapfrog step evaluates the target on
    the batch of particles whose trajectories are still growing, and the others wait. Each
    particle's trajectory, and the distribution of the returned point, are those of the
    one-particle algorithm.

    The metric M is diagonal. The leapfrog dynamics, the kinetic energy (1/2) r^T M^-1 r and the
    momentum distribution N(0, M) all use it.

    [1] https://mc-stan.org/docs/2_19/reference-manual/hamiltonian-monte-carlo.html

    Args:
        target: Target distribution of interest.
        step_size: Step size for the leapfrog integrator, a scalar or one value per particle.
        inv_metric: Diagonal of the inverse metric M^-1, one value per dimension. Defaults to
            the identity.
        selection: Point-selection rule: ``"uniform"`` (the default here,
            :class:`UniformSelection`), ``"slice"`` (:class:`SliceSelection`), ``"multinomial"``
            (:class:`MultinomialSelection`), or an object with the same methods. Slice and
            multinomial selection make the pi-invariant move of :class:`NUTSProposal`; with an
            L-kernel their weight counts the energy change twice, so they are kept here only
            for comparison. Pass an object to change a divergence threshold, e.g.
            ``MultinomialSelection(divergence_threshold=500)``.
        max_tree_depth: Maximum number of doublings of the trajectory, Stan's
            ``max_treedepth``. Defaults to 10.
        step_size_jitter: Fraction j in [0, 1) by which to jitter the step size at every move:
            each particle's step size is multiplied by U(1 - j, 1 + j), drawn independently of
            its state (Stan's ``stepsize_jitter``). Defaults to 0 (no jitter). The step size is
            an auxiliary variable with the same distribution in the forward and reverse moves,
            so its density cancels: with uniform selection the forward L-kernel weight stays
            exact, and with slice or multinomial selection the move stays pi-invariant.
        rng: Keyed random numbers: a :class:`~pysmc.random.ParticleRandom`, or a seed or
            Generator for one.

    Attributes:
        inv_metric: Diagonal of M^-1. Change it with :meth:`set_metric`.
        momentum_proposal: Momentum distribution N(0, M), set from ``inv_metric``.
        integrator: Leapfrog integrator using M^-1.
        selection: Point-selection rule.
        max_tree_depth: Maximum number of doublings of the trajectory.
        step_size_jitter: Fraction by which the step size is jittered at every move.
        last_step_size: Step size of each particle in the latest move, after jitter.
        last_proposed_positions: Point each particle's latest trajectory selected (NUTS has
            no separate accept/reject step, so this is where the particle moved).
        last_acceptance_probability: NUTS's acceptance statistic for each particle's latest
            move: the HMC acceptance probability averaged over its trajectory (Stan's
            ``accept_stat__``).
        last_cost: Gradient evaluations of each particle's latest move: its number of leapfrog
            steps.
        last_trajectory_steps: Number of leapfrog steps of each trajectory in the latest call
            to :meth:`sample_trajectories`.
        last_log_acceptance_ratio: Energy change H(x, r) - H(x', r') from the start of each
            particle's latest trajectory to its selected point.
        last_divergent: Whether each particle's latest move was divergent: its trajectory
            stopped because a point diverged under the selection rule (its ``leaf`` method),
            rather than at a U-turn or the depth limit. Slice and multinomial selection count a
            point as divergent if its joint log density is NaN or too far below the start's
            (``divergence_threshold``), uniform selection if it is not finite. A divergent point
            is never selected. Also set by :meth:`sample_trajectories`.

    A high rate of divergent moves in the final iterations means the step size is too large for
    part of the target, the metric is a poor match to it, or a region (such as a funnel's neck)
    can't be explored at this step size. Try a smaller step size, adapting the metric, or a
    reparameterisation. Divergences early in a run, from particles that start far from where the
    step size and metric suit, are expected. A divergent trajectory overflows to inf and NaN; the
    floating-point warnings from that are silenced, while those from the target's own code are
    not.
    """

    uses_gradients = True

    #: Selection rule used when ``selection`` is None.
    default_selection = "uniform"

    def __init__(
        self,
        target,
        step_size: float = 1.0,
        *,
        inv_metric=None,
        selection=None,
        max_tree_depth: int = MAX_TREE_DEPTH,
        step_size_jitter: float = 0.0,
        rng=None,
    ):
        require_gradients(target, type(self).__name__)
        self.target = target
        self.step_size = step_size
        self.selection = _make_selection(selection, self.default_selection)
        self.max_tree_depth = _check_max_tree_depth(max_tree_depth)
        self.step_size_jitter = check_jitter(step_size_jitter, "step_size_jitter")
        self.last_step_size = None
        self.last_proposed_positions = None
        self.last_acceptance_probability = None
        self.last_cost = None
        self.last_trajectory_steps = None
        self.last_log_acceptance_ratio = None
        self.last_divergent = None
        self.rng = as_particle_random(rng)
        self.integrator = LeapfrogIntegrator(target)
        self.set_metric(np.ones(target.dim) if inv_metric is None else inv_metric)

    def propose(self, smc_state):
        num = smc_state.num_particles_local
        draws = self.rng.draws(smc_state.particle_ids)
        smc_state.momenta = draw_rows(self.momentum_proposal, draws, Site.MOMENTUM, self.target.dim)
        step_size = np.broadcast_to(np.asarray(self.step_size, dtype=float), (num,))
        step_size = jitter_step_size(step_size, self.step_size_jitter, draws)
        self.last_step_size = step_size

        # The state holds the log densities and gradients at the current temperature (see
        # stored_gradients)
        grads = stored_gradients(smc_state, type(self).__name__)

        x_prime, r_prime, acceptance_rate, _, log_pdfs, grads = self.sample_trajectories(
            smc_state.positions,
            smc_state.momenta,
            grads,
            smc_state.phi,
            log_pdf0=np.asarray(smc_state.log_pdfs, dtype=float),
            step_size=step_size,
            draws=draws,
        )

        smc_state.update_samples(x_prime, r_prime, log_pdfs=log_pdfs, log_pdf_grads=grads)
        smc_state.acceptance_rate = acceptance_rate
        self.last_proposed_positions = np.array(x_prime, dtype=float)
        self.last_acceptance_probability = np.array(acceptance_rate, dtype=float)
        self.last_cost = self.last_trajectory_steps.copy()
        self.last_divergent = self.last_divergent.copy()
        self.last_log_acceptance_ratio = hmc_log_acceptance_ratio(smc_state, self.inv_metric)

        return smc_state

    def sample_trajectories(
        self, x0, r0, grad0, phi=1.0, log_pdf0=None, step_size=None, draws=None
    ):
        """Run one NUTS move for every particle, in lockstep.

        Args:
            x0: Start positions, shape (N, dim).
            r0: Start momenta, shape (N, dim).
            grad0: Gradients of the log density at ``x0``, shape (N, dim).
            phi: Temperature.
            log_pdf0: Log densities at ``x0``, shape (N,). Evaluated if not given.
            step_size: Step size of each particle, shape (N,), or a scalar. Defaults to the
                proposal's ``step_size`` (without jitter).
            draws: The move's :class:`~pysmc.random.Draws` for the N particles. Defaults to
                the next draw event, for particle ids 0 .. N - 1. Each particle's direction and
                selection draws are keyed by its tree depth and leaf, so they don't depend on
                which other trajectories are still running.

        Returns:
            (x, r, acceptance, depth, log_pdf, grad): the selected positions and momenta; the
            HMC acceptance probability min(1, exp(joint - joint0)) averaged over every leapfrog
            step of the trajectory (Stan's ``accept_stat__``, used for step-size adaptation); the
            tree depth, i.e. the number of doublings whose subtree was valid (Stan's
            ``treedepth__``); and the log densities and gradients at the selected positions.
            Whether each trajectory diverged is stored on ``last_divergent``.
        """
        x0 = np.asarray(x0, dtype=float)
        r0 = np.asarray(r0, dtype=float)
        num = len(x0)
        if step_size is None:
            step_size = self.step_size
        step = np.broadcast_to(np.asarray(step_size, dtype=float), (num,))
        inv = self.inv_metric
        if draws is None:
            draws = self.rng.draws(np.arange(num))

        if log_pdf0 is None:
            log_pdf0 = self._logpdf(x0, phi)
        joint0 = self._joint(log_pdf0, r0)
        reference = self.selection.reference(joint0, draws)

        # Both ends of every trajectory, and the point selected so far
        x_minus, r_minus, g_minus = x0.copy(), r0.copy(), np.array(grad0, dtype=float)
        x_plus, r_plus, g_plus = x0.copy(), r0.copy(), g_minus.copy()
        x_sel, r_sel = x0.copy(), r0.copy()
        lp_sel, g_sel = np.array(log_pdf0, dtype=float), g_minus.copy()

        rho = r0.copy()  # sum of the momenta over the trajectory
        log_w = np.zeros(num)  # log of the summed weights of the trajectory
        depth = np.zeros(num, dtype=int)
        sum_accept = np.zeros(num)
        num_steps = np.zeros(num, dtype=int)
        running = np.ones(num, dtype=bool)
        divergent = np.zeros(num, dtype=bool)

        for tree_depth in range(self.max_tree_depth):
            idx = np.flatnonzero(running)
            if idx.size == 0:
                break

            # Extend each trajectory backwards (-1) or forwards (+1) by 2 ** tree_depth steps
            level = draws[idx].at(sub=tree_depth, step=0)
            direction = np.where(level.uniform(Site.NUTS_DIRECTION) < 0.5, 1, -1)
            back = direction == -1
            col = back[:, None]
            sub = self._build_subtree(
                np.where(col, x_minus[idx], x_plus[idx]),
                np.where(col, r_minus[idx], r_plus[idx]),
                np.where(col, g_minus[idx], g_plus[idx]),
                direction * step[idx],
                tree_depth,
                reference[idx],
                joint0[idx],
                phi,
                level,
            )
            sum_accept[idx] += sub["sum_accept"]
            num_steps[idx] += sub["num_steps"]
            divergent[idx] |= sub["diverged"]
            valid = ~sub["stopped"]

            # Ends and momentum sums of the two halves of the extended trajectory, in time
            # order: the backward half is the new subtree if it was built backwards, and the
            # trajectory so far otherwise.
            p_first, p_last = sub["p_first"], sub["r"]
            p_bck_bck = np.where(col, p_last, r_minus[idx])
            p_bck_fwd = np.where(col, p_first, r_plus[idx])
            p_fwd_bck = np.where(col, r_minus[idx], p_first)
            p_fwd_fwd = np.where(col, r_plus[idx], p_last)
            rho_bck = np.where(col, sub["rho"], rho[idx])
            rho_fwd = np.where(col, rho[idx], sub["rho"])

            for end, key in ((x_minus, "x"), (r_minus, "r"), (g_minus, "g")):
                end[idx[back]] = sub[key][back]
            for end, key in ((x_plus, "x"), (r_plus, "r"), (g_plus, "g")):
                end[idx[~back]] = sub[key][~back]

            # Progressive sampling between the trajectory so far and a valid subtree (biased for
            # slice and multinomial selection, uniform for uniform selection)
            take = valid & self.selection.take_subtree(sub["log_w"], log_w[idx], level)
            for sel, key in (
                (x_sel, "x_sel"),
                (r_sel, "r_sel"),
                (lp_sel, "lp_sel"),
                (g_sel, "g_sel"),
            ):
                sel[idx[take]] = sub[key][take]
            log_w[idx] = np.where(valid, np.logaddexp(log_w[idx], sub["log_w"]), log_w[idx])
            depth[idx] += valid

            # No U-turn over the whole trajectory, nor across the join of its two halves. After a
            # divergent point the momenta may not be finite, so the warnings are silenced.
            with np.errstate(over="ignore", invalid="ignore"):
                rho_new = rho_bck + rho_fwd
                rho[idx] = np.where(valid[:, None], rho_new, rho[idx])
                keep_going = (
                    _no_u_turn(inv * p_bck_bck, inv * p_fwd_fwd, rho_new)
                    & _no_u_turn(inv * p_bck_bck, inv * p_fwd_bck, rho_bck + p_fwd_bck)
                    & _no_u_turn(inv * p_bck_fwd, inv * p_fwd_fwd, rho_fwd + p_bck_fwd)
                )
            running[idx] = valid & keep_going

        acceptance = sum_accept / np.maximum(num_steps, 1)
        self.last_trajectory_steps = num_steps
        self.last_divergent = divergent
        return x_sel, r_sel, acceptance, depth, lp_sel, g_sel

    def _build_subtree(self, x, r, g, signed_step, tree_depth, reference, joint0, phi, draws):
        """Take 2 ** tree_depth leapfrog steps from (x, r, g) for a batch of particles.

        This is Stan's recursive ``build_tree`` unrolled into a loop over the leaves. A subtree
        is invalid, and a particle stops, as soon as a point diverges or a block of 2, 4, ...
        consecutive steps (aligned as in the recursion) fails the no-U-turn criterion: over the
        whole block, or across the join of its two halves (each half extended by the nearest
        point of the other). The point is drawn in proportion to the selection rule's weights by
        reservoir sampling, which has the distribution of the recursion's merges.

        The reservoir draw at leaf j (j >= 1) is keyed by ``step = j`` of ``draws``, which is
        bound to the batch and the tree depth.

        Returns:
            A dict with the last point reached (``x``, ``r``, ``g``), the momentum at the first
            (``p_first``), the selected point (``x_sel``, ``r_sel``, ``lp_sel``, ``g_sel``),
            the momentum sum ``rho``, the log of the summed weights ``log_w``, whether the
            subtree is invalid (``stopped``), whether it stopped at a divergent point
            (``diverged``, a subset of ``stopped``), and the sum and number of the HMC
            acceptance probabilities (``sum_accept``, ``num_steps``).
        """
        num, dim = x.shape
        x, r, g = x.copy(), r.copy(), g.copy()
        x_sel, r_sel, g_sel = x.copy(), r.copy(), g.copy()
        lp_sel = np.zeros(num)
        log_w = np.full(num, -np.inf)
        stopped = np.zeros(num, dtype=bool)
        diverged = np.zeros(num, dtype=bool)
        sum_accept = np.zeros(num)
        num_steps = np.zeros(num, dtype=int)
        p_first = np.zeros((num, dim))
        rho_sub = np.zeros((num, dim))

        # Per level 1..tree_depth (index 0 unused), for the current block of 2 ** level steps:
        # the velocity at its first point; the momentum sum of its first half and the momentum
        # and velocity at that half's last point; and the momentum and velocity at the first
        # point of its second half.
        shape = (tree_depth + 1, num, dim)
        first_ps = np.empty(shape)
        init_rho, init_end_p, init_end_ps = np.empty(shape), np.empty(shape), np.empty(shape)
        final_first_p, final_first_ps = np.empty(shape), np.empty(shape)

        for leaf in range(2**tree_depth):
            a = np.flatnonzero(~stopped)
            if a.size == 0:
                break

            x_a, r_a, g_a, lp_a = self.integrator.step(x[a], r[a], g[a], signed_step[a], phi)
            x[a], r[a], g[a] = x_a, r_a, g_a
            joint = self._joint(lp_a, r_a)
            if leaf == 0:
                p_first[a] = r_a

            log_w_leaf, leaf_diverged = self.selection.leaf(joint, reference[a])
            diverged[a] = leaf_diverged
            stop = np.array(leaf_diverged, dtype=bool)
            with np.errstate(over="ignore", invalid="ignore"):
                accept_prob = np.exp(joint - joint0[a])
            sum_accept[a] += np.where(np.isnan(accept_prob), 0.0, np.minimum(1.0, accept_prob))
            num_steps[a] += 1

            # Reservoir sampling: replace with probability w_leaf / (weights so far)
            log_w[a] = np.logaddexp(log_w[a], log_w_leaf)
            if leaf == 0:
                replace = np.ones(a.size, dtype=bool)
            else:
                replace = _take(draws[a].at(step=leaf), log_w_leaf, log_w[a])
            for sel, new in ((x_sel, x_a), (r_sel, r_a), (lp_sel, lp_a), (g_sel, g_a)):
                sel[a[replace]] = new[replace]

            # Merge the blocks that end at this leaf, from the smallest up, summing momenta in
            # the recursion's order (first half + second half) and checking each merge. After a
            # divergent point the momenta may not be finite (see _no_u_turn).
            with np.errstate(over="ignore", invalid="ignore"):
                ps_a = self.inv_metric * r_a
            total = r_a  # momentum sum of the block (of 1, 2, 4, ... steps) ending here
            merging = True
            for level in range(1, tree_depth + 1):
                block, half = 2**level, 2 ** (level - 1)
                pos = leaf % block
                if pos == 0:
                    first_ps[level, a] = ps_a
                if pos == half:
                    final_first_p[level, a], final_first_ps[level, a] = r_a, ps_a
                if not merging:
                    continue
                if pos == half - 1:
                    # This leaf ends the first half of the level's block
                    init_rho[level, a] = total
                    init_end_p[level, a], init_end_ps[level, a] = r_a, ps_a
                    merging = False
                else:
                    # This leaf ends the level's block: merge its two halves
                    rho_init, rho_final = init_rho[level, a], total
                    with np.errstate(over="ignore", invalid="ignore"):
                        total = rho_init + rho_final
                        rho_join_init = rho_init + final_first_p[level, a]
                        rho_join_final = rho_final + init_end_p[level, a]
                    stop |= ~(
                        _no_u_turn(first_ps[level, a], ps_a, total)
                        & _no_u_turn(first_ps[level, a], final_first_ps[level, a], rho_join_init)
                        & _no_u_turn(init_end_ps[level, a], ps_a, rho_join_final)
                    )
            if merging:
                rho_sub[a] = total  # this leaf ends the whole subtree
            stopped[a] = stop

        return {
            "x": x,
            "r": r,
            "g": g,
            "p_first": p_first,
            "x_sel": x_sel,
            "r_sel": r_sel,
            "lp_sel": lp_sel,
            "g_sel": g_sel,
            "rho": rho_sub,
            "log_w": log_w,
            "stopped": stopped,
            "diverged": diverged,
            "sum_accept": sum_accept,
            "num_steps": num_steps,
        }

    def _kinetic(self, r):
        """Kinetic energy (1/2) r^T M^-1 r of each row of ``r``. A divergent point's momentum
        may overflow it, or be NaN; the warnings are silenced and the point diverges."""
        with np.errstate(over="ignore", invalid="ignore"):
            return 0.5 * np.sum(r * (self.inv_metric * r), axis=1)

    def _joint(self, log_pdf, r):
        """Joint log density log pi(x) - (1/2) r^T M^-1 r, NaN at a divergent point (silenced)."""
        kinetic = self._kinetic(r)
        with np.errstate(invalid="ignore"):
            return log_pdf - kinetic

    def _logpdf(self, x, phi):
        # Some targets (e.g. SciPy frozen distributions) return a scalar for a single row
        return np.reshape(self.target.logpdf(x, phi=phi), (len(x),))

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

    def set_metric(self, inv_metric):
        """Set the diagonal inverse metric M^-1 and the matching momentum distribution N(0, M).

        The leapfrog dynamics, the kinetic energy (1/2) r^T M^-1 r and the momentum distribution
        must use the same M, so they are always updated together.

        Args:
            inv_metric: Diagonal of M^-1, one value per dimension.
        """
        self.inv_metric = check_inv_metric(inv_metric, self.target.dim)
        self.integrator.set_metric(self.inv_metric)
        self.momentum_proposal = gaussian_momentum(self.inv_metric)

    def set_step_size(self, step_size):
        self.step_size = step_size


class NUTSProposal(UnadjustedNUTSProposal):
    """NUTS used as a pi-invariant MCMC kernel (adjusted NUTS).

    The point is chosen among the trajectory points by slice sampling (the default) or
    multinomial sampling, which accounts for the energy change, so the move leaves the target
    invariant with no separate accept/reject step. (An extra HMC-style accept/reject step on the
    returned point is not a valid Metropolis-Hastings correction for NUTS and would break that
    invariance.) Use it as an MCMC kernel, with the asymptotic L-kernel. Uniform selection is
    not pi-invariant, so it is refused here; it is :class:`UnadjustedNUTSProposal`'s move.
    """

    default_selection = "slice"

    def __init__(self, target, step_size: float = 1.0, *, selection=None, **kwargs):
        super().__init__(target, step_size, selection=selection, **kwargs)
        if isinstance(self.selection, UniformSelection):
            raise ValueError(
                "NUTSProposal is the pi-invariant NUTS move, which needs slice or multinomial "
                "selection; uniform selection is the unadjusted move, UnadjustedNUTSProposal."
            )
