import autograd.numpy as np

from pysmc.proposal.base import ProposalBase, require_gradients
from pysmc.proposal.utils import check_inv_metric, draw_rows, gaussian_momentum, logpdf_and_grad

#: The trajectory doubles at most ``MAX_TREE_DEPTH + 1`` times, so it has at most
#: ``2 ** (MAX_TREE_DEPTH + 1) - 1`` leapfrog steps.
MAX_TREE_DEPTH = 10


class SliceSelection:
    """Slice-sampling point selection of Hoffman & Gelman (2014), Algorithm 3.

    A selection rule decides which trajectory points can be returned and when the trajectory
    diverges. The tree building calls it in three places, each on a batch of particles:

    - :meth:`log_slice`, once per move, from the joint log density at the start;
    - :meth:`leaf`, at every new trajectory point;
    - :meth:`take_subtree`, after each doubling, to choose between the point sampled so far and
      the one sampled from the new subtree.

    Within a subtree the point is always chosen uniformly among the points :meth:`leaf` counts,
    so another rule (for example, uniform selection over the whole tree) only needs these three
    methods.

    Attributes:
        divergence_threshold: A point diverges if its joint log density is this far below the
            slice level.
    """

    divergence_threshold = 100.0

    def log_slice(self, joint, rng):
        """Log slice level, log u = joint - Exp(1), one value per particle."""
        return joint - rng.exponential(1.0, size=joint.shape)

    def leaf(self, joint, log_slice):
        """Return (count, diverged): whether each new point lies in the slice, and whether its
        joint log density is ``divergence_threshold`` or more below the slice level."""
        count = (log_slice < joint).astype(int)
        diverged = (log_slice - self.divergence_threshold) >= joint
        return count, diverged

    def take_subtree(self, n_subtree, n_tree, rng):
        """Biased progressive sampling: take the new subtree's point with probability
        min(1, n_subtree / n_tree)."""
        return rng.uniform(size=n_subtree.shape) < np.minimum(1.0, n_subtree / n_tree)


class UnadjustedNUTSProposal(ProposalBase):
    """No-U-Turn Sampler (NUTS) proposal

    Propagate samples with NUTS (Hoffman & Gelman, Algorithm 3), which builds a leapfrog
    trajectory until it makes a U-turn and selects a point from it by slice sampling.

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
        selection: Point-selection rule, with the methods of :class:`SliceSelection` (the
            default).
        rng: Random number generator.

    Attributes:
        inv_metric: Diagonal of M^-1. Change it with :meth:`set_metric`.
        momentum_proposal: Momentum distribution N(0, M), set from ``inv_metric``.
        selection: Point-selection rule.
    """

    uses_gradients = True
    max_tree_depth = MAX_TREE_DEPTH

    def __init__(
        self,
        target,
        step_size: float = 1.0,
        *,
        inv_metric=None,
        selection=None,
        rng=None,
    ):
        require_gradients(target, type(self).__name__)
        if rng is None:
            rng = np.random.default_rng()
        self.target = target
        self.step_size = step_size
        self.selection = SliceSelection() if selection is None else selection
        self.rng = rng
        self.set_metric(np.ones(target.dim) if inv_metric is None else inv_metric)

    def propose(self, smc_state):
        num = smc_state.num_particles_local
        smc_state.momenta = draw_rows(self.momentum_proposal, num, self.target.dim, self.rng)

        # Log densities and gradients at the current temperature (the state may hold them at an
        # earlier one)
        log_pdfs, smc_state.log_pdf_grads = logpdf_and_grad(
            self.target, smc_state.positions, smc_state.phi
        )

        x_prime, r_prime, acceptance_rate, _, log_pdfs, grads = self.sample_trajectories(
            smc_state.positions,
            smc_state.momenta,
            smc_state.log_pdf_grads,
            smc_state.phi,
            log_pdf0=log_pdfs,
        )

        smc_state.update_samples(x_prime, r_prime, log_pdfs=log_pdfs, log_pdf_grads=grads)
        smc_state.acceptance_rate = acceptance_rate

        return smc_state

    def sample_trajectories(self, x0, r0, grad0, phi=1.0, log_pdf0=None):
        """Run one NUTS move for every particle, in lockstep.

        Args:
            x0: Start positions, shape (N, dim).
            r0: Start momenta, shape (N, dim).
            grad0: Gradients of the log density at ``x0``, shape (N, dim).
            phi: Temperature.
            log_pdf0: Log densities at ``x0``, shape (N,). Evaluated if not given.

        Returns:
            (x, r, acceptance, depth, log_pdf, grad): the selected positions and momenta, the
            mean HMC acceptance probability over the last subtree (Hoffman & Gelman's statistic
            for step-size adaptation), the number of doublings of each trajectory, and the log
            densities and gradients at the selected positions.
        """
        x0 = np.asarray(x0, dtype=float)
        r0 = np.asarray(r0, dtype=float)
        num = len(x0)
        step = np.broadcast_to(np.asarray(self.step_size, dtype=float), (num,))

        if log_pdf0 is None:
            log_pdf0 = self._logpdf(x0, phi)
        joint0 = log_pdf0 - self._kinetic(r0)
        log_u = self.selection.log_slice(joint0, self.rng)

        # Both ends of every trajectory, and the point selected so far
        x_minus, r_minus, g_minus = x0.copy(), r0.copy(), np.array(grad0, dtype=float)
        x_plus, r_plus, g_plus = x0.copy(), r0.copy(), g_minus.copy()
        x_sel, r_sel = x0.copy(), r0.copy()
        lp_sel, g_sel = np.array(log_pdf0, dtype=float), g_minus.copy()

        n = np.ones(num, dtype=int)
        depth = np.zeros(num, dtype=int)
        acceptance = np.zeros(num)
        running = np.ones(num, dtype=bool)

        for tree_depth in range(self.max_tree_depth + 1):
            idx = np.flatnonzero(running)
            if idx.size == 0:
                break

            # Extend each trajectory backwards (-1) or forwards (+1) by 2 ** tree_depth steps
            direction = np.where(self.rng.uniform(size=idx.size) < 0.5, 1, -1)
            back = direction == -1
            x_edge = np.where(back[:, None], x_minus[idx], x_plus[idx])
            r_edge = np.where(back[:, None], r_minus[idx], r_plus[idx])
            g_edge = np.where(back[:, None], g_minus[idx], g_plus[idx])

            sub = self._build_subtree(
                x_edge,
                r_edge,
                g_edge,
                direction * step[idx],
                tree_depth,
                log_u[idx],
                joint0[idx],
                phi,
            )
            x_edge, r_edge, g_edge, x_sub, r_sub, lp_sub, g_sub, n_sub, stopped, alpha, n_alpha = (
                sub
            )

            for end, new in ((x_minus, x_edge), (r_minus, r_edge), (g_minus, g_edge)):
                end[idx[back]] = new[back]
            for end, new in ((x_plus, x_edge), (r_plus, r_edge), (g_plus, g_edge)):
                end[idx[~back]] = new[~back]

            take = ~stopped & self.selection.take_subtree(n_sub, n[idx], self.rng)
            for sel, new in ((x_sel, x_sub), (r_sel, r_sub), (lp_sel, lp_sub), (g_sel, g_sub)):
                sel[idx[take]] = new[take]

            n[idx] += n_sub
            acceptance[idx] = alpha / n_alpha
            depth[idx] += 1
            u_turn = self._u_turn(x_minus[idx], x_plus[idx], r_minus[idx], r_plus[idx])
            running[idx] = ~(stopped | u_turn)

        return x_sel, r_sel, acceptance, depth, lp_sel, g_sel

    def _build_subtree(self, x, r, g, signed_step, tree_depth, log_u, joint0, phi):
        """Take 2 ** tree_depth leapfrog steps from (x, r, g) for a batch of particles.

        A particle stops early if a point diverges or a block of 2, 4, ... consecutive steps
        (aligned as in the recursive tree) makes a U-turn. Its point is chosen uniformly among
        the counted points by reservoir sampling, which has the distribution of the recursive
        tree's merges.

        Returns:
            The last point reached (x, r, g), the selected point (x, r) with its log density and
            gradient, the number of counted points, whether the subtree stopped, and the sum and
            number of the HMC acceptance probabilities.
        """
        num = len(x)
        x, r, g = x.copy(), r.copy(), g.copy()
        x_sub, r_sub, g_sub = x.copy(), r.copy(), g.copy()
        lp_sub = np.zeros(num)
        n_sub = np.zeros(num, dtype=int)
        stopped = np.zeros(num, dtype=bool)
        alpha = np.zeros(num)
        n_alpha = np.zeros(num, dtype=int)
        # First point of the current block at each level 1..tree_depth (level 0 unused)
        block_x = np.empty((tree_depth + 1,) + x.shape)
        block_r = np.empty((tree_depth + 1,) + x.shape)

        for leaf in range(2**tree_depth):
            a = np.flatnonzero(~stopped)
            if a.size == 0:
                break

            x_a, r_a, g_a, lp_a = self._leapfrog(x[a], r[a], g[a], signed_step[a], phi)
            x[a], r[a], g[a] = x_a, r_a, g_a
            joint = lp_a - self._kinetic(r_a)

            count, stop = self.selection.leaf(joint, log_u[a])
            accept_prob = np.exp(joint - joint0[a])
            alpha[a] += np.where(np.isnan(accept_prob), 0.0, np.minimum(1.0, accept_prob))
            n_alpha[a] += 1

            n_sub[a] += count
            if leaf == 0:
                replace = np.ones(a.size, dtype=bool)
            else:
                replace = (count > 0) & (self.rng.uniform(size=a.size) * n_sub[a] < count)
            for sel, new in ((x_sub, x_a), (r_sub, r_a), (lp_sub, lp_a), (g_sub, g_a)):
                sel[a[replace]] = new[replace]

            sign = np.sign(signed_step[a])
            for level in range(1, tree_depth + 1):
                block = 2**level
                if leaf % block == 0:
                    block_x[level, a], block_r[level, a] = x_a, r_a
                elif leaf % block == block - 1:
                    stop |= self._u_turn_ordered(
                        block_x[level, a], x_a, block_r[level, a], r_a, sign
                    )
            stopped[a] = stop

        return x, r, g, x_sub, r_sub, lp_sub, g_sub, n_sub, stopped, alpha, n_alpha

    def _u_turn_ordered(self, x_first, x_last, r_first, r_last, sign):
        """U-turn check for points ordered in the direction of integration ``sign``."""
        dx = sign[:, None] * (x_last - x_first)
        return (np.sum(dx * r_first, axis=1) < 0) | (np.sum(dx * r_last, axis=1) < 0)

    def _u_turn(self, x_minus, x_plus, r_minus, r_plus):
        """Whether the trajectory from (x-, r-) to (x+, r+) makes a U-turn."""
        dx = x_plus - x_minus
        return (np.sum(dx * r_minus, axis=1) < 0) | (np.sum(dx * r_plus, axis=1) < 0)

    def _leapfrog(self, x, r, g, signed_step, phi):
        """One leapfrog step; also returns the log density at the new position."""
        half = (signed_step / 2)[:, None]
        r = r + half * g
        x = x + signed_step[:, None] * (self.inv_metric * r)
        log_pdf, g = logpdf_and_grad(self.target, x, phi)
        r = r + half * g
        return x, r, g, log_pdf

    def _kinetic(self, r):
        return 0.5 * np.sum(r * (self.inv_metric * r), axis=1)

    def _logpdf(self, x, phi):
        # Some targets (e.g. SciPy frozen distributions) return a scalar for a single row
        return np.reshape(self.target.logpdf(x, phi=phi), (len(x),))

    def NUTSLeapfrog(self, x, r, grad_x, direction, step_size, temperature=1.0):
        """
        Description
        -----------
        Performs a single Leapfrog step returning the final position, momentum and gradient.
        """

        r = np.add(r, (direction * step_size / 2) * grad_x)
        x = np.add(x, direction * step_size * np.multiply(self.inv_metric, r))

        grad_x = self.target.logpdfgrad(x, phi=temperature)

        r = np.add(r, (direction * step_size / 2) * grad_x)

        return x, r, grad_x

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

        The kinetic energy (1/2) r^T M^-1 r and the momentum distribution must use the same M,
        so they are always updated together.

        Args:
            inv_metric: Diagonal of M^-1, one value per dimension.
        """
        self.inv_metric = check_inv_metric(inv_metric, self.target.dim)
        self.momentum_proposal = gaussian_momentum(self.inv_metric)

    def set_step_size(self, step_size):
        self.step_size = step_size


class NUTSProposal(UnadjustedNUTSProposal):
    """NUTS used as a pi-invariant MCMC kernel.

    NUTS already leaves the target invariant: it chooses among the trajectory points by slice
    sampling (Hoffman & Gelman, Algorithm 3). An extra HMC-style accept/reject step on the
    returned point is not a valid Metropolis-Hastings correction for NUTS and breaks that
    invariance, so this class applies the plain NUTS move. It is kept so that samplers can
    select NUTS as an accept/reject (MCMC) kernel, paired with the asymptotic L-kernel.
    """
