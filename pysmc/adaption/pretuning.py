"""Pre-tuning of the tempered sampler's step sizes, numbers of steps and RW scales.

Follows Buchholz, Chopin & Jacob, "Adaptive tuning of Hamiltonian Monte Carlo within sequential
Monte Carlo", arXiv:1808.07730 (v2, 2020): Section 3.3 and Algorithm 6 for HMC, and Section 3.4
for RW, with details the paper leaves out taken from the authors' code
(github.com/alexanderbuchholz/hsmc).

Before each move, every particle makes one trial move with a random step size (and, for HMC, a
random number of steps). The trial moves are discarded; their results choose the real move's
values:

1. **Trial range.** Trial step sizes are drawn from U(0, eps_max), and for HMC numbers of steps
   from U{1, ..., L_max}.
2. **Fit.** A median regression through the origin, abs(log acceptance ratio) = a * eps^2, gives
   eps* = sqrt(abs(log target) / a), the step size whose median trial move has the target acceptance
   probability (0.9 for HMC and NUTS, 0.234 for RW). The next trial range is
   eps_max = max(eps*, the largest trial step size whose abs(log acceptance ratio) was below
   abs(log target)), as in the code.
3. **Choice.** Each particle's values for the real move are drawn from all N trial values, with
   probabilities proportional to their scores: the squared jump in units of the particles' spread
   times the acceptance probability, divided by the move's cost (Eq. 6).
4. **L_max** (HMC, from the code). With m the largest chosen number of steps: if more than 10% of
   the chosen numbers equal m, L_max becomes m + 5; if fewer than 5% do, m - 5 (but at least 1).

From the paper's text: the HMC target (0.9) and the RW target (0.234; the code uses 0.3). From
the code: the fit through the origin (the paper writes a0 + a1 eps^2), the trial range rule, the
L_max rule and its start (25; the paper says 100), the initial trial range (0.1, or 0.01 above 70
dimensions, for HMC; 1 for RW), and clipping abs(log acceptance ratio) at 1e6.

Ours: the NUTS version, which fits -log of NUTS's acceptance statistic (the HMC acceptance
probability averaged over the trajectory), because the point NUTS selects is biased towards low
energy error; weighting the fit and the draws by the particles' weights, since PySMC does not
resample every iteration; and the fallbacks when the fit fails.

Under MPI, the fit and the draws use all N particles' trial values, gathered from every rank, so
every rank has the same trial range and L_max and draws from the whole sample set.
"""

import autograd.numpy as np

from pysmc.executor.base import gather_all
from pysmc.executor.sequential import SequentialExecutor
from pysmc.proposal.hmc import UnadjustedHMCProposal
from pysmc.proposal.nuts import UnadjustedNUTSProposal
from pysmc.proposal.rw import UnadjustedRWProposal
from pysmc.random import Site, as_particle_random

#: Target acceptance probability of the median trial move, by proposal kind.
DEFAULT_TARGET_ACCEPTANCE = {"rw": 0.234, "hmc": 0.9, "nuts": 0.9}


def proposal_kind(forward_kernel):
    """``"rw"``, ``"hmc"`` or ``"nuts"`` for one of PySMC's proposals."""
    if isinstance(forward_kernel, UnadjustedNUTSProposal):
        return "nuts"
    if isinstance(forward_kernel, UnadjustedHMCProposal):
        return "hmc"
    if isinstance(forward_kernel, UnadjustedRWProposal):
        return "rw"
    raise TypeError(
        f"Pre-tuning supports the RW, HMC and NUTS proposals, not {type(forward_kernel).__name__}."
    )


def weighted_median(values, weights):
    """The lower weighted median of ``values``: the smallest value with half the weight at or
    below it. Zero-weight values are ignored."""
    values, weights = np.asarray(values, float), np.asarray(weights, float)
    keep = weights > 0
    values, weights = values[keep], weights[keep]
    order = np.argsort(values, kind="stable")
    cumulative = np.cumsum(weights[order])
    return values[order][np.searchsorted(cumulative, 0.5 * cumulative[-1])]


def fit_through_origin(x, y, weights):
    """Least-absolute-deviation fit of y = a * x through the origin, for x > 0.

    Minimising sum_i w_i abs(y_i - a x_i) = sum_i (w_i x_i) abs(y_i / x_i - a) gives the weighted
    median of y_i / x_i with weights w_i x_i, so no regression package is needed.
    """
    x, y, weights = np.asarray(x, float), np.asarray(y, float), np.asarray(weights, float)
    return weighted_median(y / x, weights * x)


def draw_from_scores(scores, draws, site):
    """One draw per particle of ``draws`` from ``range(len(scores))``, with probabilities
    proportional to ``scores``, or uniform over all of them if no score is positive.

    ``scores`` must be the same array on every process (e.g. gathered in rank order), so each
    particle's draw, by the inverse CDF of its own uniform at ``site``, doesn't depend on the
    process.

    Returns:
        ``(index, uniform)``: the indices, and whether the draws were uniform because no score
        was positive.
    """
    scores = np.asarray(scores, dtype=float)
    cdf = np.cumsum(scores)
    total = cdf[-1] if cdf.size else 0.0
    if not total > 0:
        return draws.integers(site, 0, scores.size), True
    index = np.searchsorted(cdf, draws.uniform(site) * total, side="right")
    return np.minimum(index, scores.size - 1), False


def update_max_num_steps(chosen, current, change, raise_fraction, lower_fraction):
    """The HMC L_max rule of the authors' code, given every particle's chosen number of steps.

    With m the largest chosen number: if more than ``raise_fraction`` of the chosen numbers equal
    m, the new L_max is m + ``change``; if fewer than ``lower_fraction`` do, m - ``change`` when
    that is at least 1; otherwise it stays ``current``.
    """
    chosen = np.asarray(chosen)
    largest = int(np.max(chosen))
    at_largest = np.mean(chosen == largest)
    if at_largest > raise_fraction:
        return largest + change
    if at_largest < lower_fraction and largest - change >= 1:
        return largest - change
    return current


def _check_target(value):
    if isinstance(value, bool) or not np.isscalar(value) or not 0 < value < 1:
        raise ValueError(f"target_acceptance must be in (0, 1), got {value!r}.")
    return float(value)


def _check_positive_float(value, name):
    if isinstance(value, bool) or not np.isscalar(value) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number, got {value!r}.")
    return float(value)


def _check_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


class PreTuning:
    """Chooses each particle's step size (and HMC number of steps, or RW scale) before a move.

    See the module docstring for the method. One :meth:`tune` call runs one trial move per
    particle on a copy of the state, then sets the forward kernel's per-particle values for the
    real move. The kernel's metric (HMC/NUTS inverse metric, or RW step variance) should already
    be set from the particles, since the scores measure jumps in its units.

    Args:
        kind: ``"rw"``, ``"hmc"`` or ``"nuts"`` (see :func:`proposal_kind`).
        dim: Dimension of the target.
        executor: Executor the sampler runs on. Defaults to a single process.
        rng: Keyed random numbers (a :class:`~pysmc.random.ParticleRandom`, or a seed or
            Generator for one) for the trial values and the draws.
        target_acceptance: Acceptance probability of the median trial move. Defaults to 0.234
            for RW and 0.9 for HMC and NUTS.
        initial_trial_max: First upper end of the trial range (eps_max, or the RW s_max).
            Defaults to 1 for RW, and for HMC and NUTS to 0.1, or 0.01 above 70 dimensions.
        max_num_steps: First L_max for HMC (default 25).
        num_steps_change: Change in L_max at each update (default 5).
        raise_fraction: L_max rises when more than this fraction of the chosen numbers of steps
            equal the largest of them (default 0.1).
        lower_fraction: L_max falls when fewer than this fraction do (default 0.05).
        log_ratio_clip: abs(log acceptance ratio) values are clipped at this before the fit
            (default 1e6), so diverging trial moves can't dominate it.
        trial_max_tree_depth: NUTS only: a cap on the trial moves' tree depth (default None, no
            cap beyond the kernel's own). Trial step sizes near zero build deep trees, so the
            trials can cost several times the move itself. A cap near the depth the real moves
            reach cuts that cost; too low a cap truncates the trials and biases the chosen step
            sizes upwards (on a 6-D Gaussian: a cap of 6 halved the trial cost with the same
            step sizes, a cap of 4 raised them by about 25%).

    Attributes:
        trial_max: Upper end of the next trial range.
        max_num_steps: L_max for the next trial range (HMC).
        last: Summary of the latest :meth:`tune` call, a dict with ``trial_max`` (the range the
            trials used), ``fitted`` (eps* or s*, NaN if the fit failed), ``max_num_steps``,
            ``step_size_mean`` and ``step_size_sd`` (of the chosen values, weighted by the
            particles' weights), ``num_steps_mean`` (HMC), ``num_trial_evaluations`` (target or
            gradient evaluations of the trial moves, over all processes) and ``fallback`` (True if
            a fallback was used).
        last_trial: The latest trials over all processes, for diagnostics: ``step`` (trial step
            sizes or scales), ``num_steps`` (HMC, else None), ``response`` (the fit's clipped
            abs(log acceptance ratio), or -log of NUTS's acceptance statistic), ``weights`` (the
            particles' weights), ``score`` (scores times the particles' weights) and ``index``
            (each local particle's chosen trial).
    """

    def __init__(
        self,
        kind,
        dim,
        executor=None,
        rng=None,
        *,
        target_acceptance=None,
        initial_trial_max=None,
        max_num_steps=25,
        num_steps_change=5,
        raise_fraction=0.1,
        lower_fraction=0.05,
        log_ratio_clip=1e6,
        trial_max_tree_depth=None,
    ):
        if kind not in DEFAULT_TARGET_ACCEPTANCE:
            raise ValueError(f"kind must be 'rw', 'hmc' or 'nuts', got {kind!r}.")
        if executor is None:
            executor = SequentialExecutor()
        if target_acceptance is None:
            target_acceptance = DEFAULT_TARGET_ACCEPTANCE[kind]
        if initial_trial_max is None:
            initial_trial_max = 1.0 if kind == "rw" else (0.1 if dim <= 70 else 0.01)
        self.kind = kind
        self.executor = executor
        self.rng = as_particle_random(rng)
        self.target_acceptance = _check_target(target_acceptance)
        self.trial_max = _check_positive_float(initial_trial_max, "initial_trial_max")
        self.max_num_steps = _check_positive_int(max_num_steps, "max_num_steps")
        self.num_steps_change = _check_positive_int(num_steps_change, "num_steps_change")
        if not 0 <= lower_fraction <= raise_fraction <= 1:
            raise ValueError("Need 0 <= lower_fraction <= raise_fraction <= 1.")
        self.raise_fraction = float(raise_fraction)
        self.lower_fraction = float(lower_fraction)
        self.log_ratio_clip = _check_positive_float(log_ratio_clip, "log_ratio_clip")
        if trial_max_tree_depth is not None:
            if kind != "nuts":
                raise ValueError("trial_max_tree_depth applies to NUTS only.")
            trial_max_tree_depth = _check_positive_int(trial_max_tree_depth, "trial_max_tree_depth")
        self.trial_max_tree_depth = trial_max_tree_depth
        self.last = None
        self.last_trial = None

    @property
    def target_log_ratio(self):
        """abs(log target_acceptance), the fit's target value."""
        return abs(np.log(self.target_acceptance))

    def tune(self, smc_state, forward_kernel):
        """Run the trial moves and set ``forward_kernel``'s per-particle values for the move."""
        executor = self.executor
        weights = np.asarray(smc_state.normalised_weights, dtype=float)
        trial_max, max_num_steps = self.trial_max, self.max_num_steps

        # 1. Trial values: step sizes in (0, trial_max], numbers of steps in {1, ..., L_max}
        draws = self.rng.draws(smc_state.particle_ids)
        step = trial_max * draws.uniform(Site.PRETUNE_STEP)
        num_steps = (
            draws.integers(Site.PRETUNE_NUM_STEPS, 1, max_num_steps + 1)
            if self.kind == "hmc"
            else None
        )
        self._set(forward_kernel, step, num_steps)
        self._trial_moves(smc_state, forward_kernel)
        if self.kind != "rw":
            step = np.asarray(forward_kernel.last_step_size, dtype=float)  # after any jitter
        if self.kind == "hmc":
            num_steps = np.asarray(forward_kernel.last_num_steps, dtype=int)
        log_ratio = np.asarray(forward_kernel.last_log_acceptance_ratio, dtype=float)
        cost = np.asarray(forward_kernel.last_cost, dtype=float)
        num_trial_evaluations = int(executor.sum(np.sum(cost)))

        # Acceptance probability and the regression's response
        if self.kind == "nuts":
            probability = np.asarray(forward_kernel.last_acceptance_probability, dtype=float)
            with np.errstate(divide="ignore"):
                response = -np.log(probability)
        else:
            with np.errstate(over="ignore"):
                probability = np.minimum(1.0, np.exp(log_ratio))
            response = np.abs(log_ratio)
        response = np.clip(response, 0.0, self.log_ratio_clip)  # +inf becomes the clip; NaN stays
        probability = np.where(np.isfinite(probability), probability, 0.0)

        # Scores (Eq. 6): squared jump in the particles' units, times acceptance, over cost
        spread = forward_kernel.variance if self.kind == "rw" else forward_kernel.inv_metric
        start = smc_state.positions
        with np.errstate(over="ignore", invalid="ignore"):
            jump = np.sum((forward_kernel.last_proposed_positions - start) ** 2 / spread, axis=1)
            score = jump * probability / np.maximum(cost, 1.0)
        score = np.where(np.isfinite(score), score, 0.0)

        # 2. Fit eps* on all N particles' trials, and the next trial range
        all_step = gather_all(step, executor)
        all_response = gather_all(response, executor)
        all_weights = gather_all(weights, executor)
        usable = (all_weights > 0) & np.isfinite(all_response)
        fallback = False
        fitted = np.nan
        if np.sum(usable) < 2:
            fallback = True
            next_trial_max = 0.5 * trial_max
        else:
            a = fit_through_origin(all_step[usable] ** 2, all_response[usable], all_weights[usable])
            if np.isfinite(a) and a > 0:
                fitted = float(np.sqrt(self.target_log_ratio / a))
            if not (np.isfinite(fitted) and fitted > 0):
                fallback = True
                fitted = float(np.average(all_step[usable], weights=all_weights[usable]))
            good = usable & (all_response < self.target_log_ratio)
            largest_good = float(np.max(all_step[good])) if np.any(good) else 0.0
            next_trial_max = max(fitted, largest_good)

        # 3. Each particle's values for the move, drawn from all N trials in proportion to their
        # scores (and the particles' weights)
        all_score = gather_all(score * weights, executor)
        index, uniform = draw_from_scores(all_score, draws, Site.PRETUNE_POOL)
        fallback = fallback or uniform
        chosen_step = all_step[index]
        all_num_steps = gather_all(num_steps, executor) if self.kind == "hmc" else None
        chosen_num_steps = all_num_steps[index] if self.kind == "hmc" else None
        self._set(forward_kernel, chosen_step, chosen_num_steps)
        self.last_trial = {
            "step": all_step,
            "num_steps": all_num_steps,
            "response": all_response,
            "weights": all_weights,
            "score": all_score,
            "index": index,
        }

        # 4. L_max (HMC): relative to the largest chosen number of steps, as in the code
        num_steps_mean = np.nan
        if self.kind == "hmc":
            self.max_num_steps = update_max_num_steps(
                gather_all(chosen_num_steps, executor),
                self.max_num_steps,
                self.num_steps_change,
                self.raise_fraction,
                self.lower_fraction,
            )
            num_steps_mean = float(executor.weighted_sum(chosen_num_steps.astype(float), weights))

        self.trial_max = float(next_trial_max)
        step_mean = float(executor.weighted_sum(chosen_step, weights))
        step_sd = float(np.sqrt(executor.weighted_sum((chosen_step - step_mean) ** 2, weights)))
        self.last = {
            "trial_max": trial_max,
            "fitted": fitted,
            "max_num_steps": float(self.max_num_steps) if self.kind == "hmc" else np.nan,
            "step_size_mean": step_mean,
            "step_size_sd": step_sd,
            "num_steps_mean": num_steps_mean,
            "num_trial_evaluations": num_trial_evaluations,
            "fallback": fallback,
        }
        return smc_state

    def _trial_moves(self, smc_state, forward_kernel):
        """One move per particle on a copy of the state, with the NUTS depth cap if any."""
        if self.trial_max_tree_depth is None:
            forward_kernel.propose(smc_state.copy())
            return
        depth = forward_kernel.max_tree_depth
        forward_kernel.max_tree_depth = min(depth, self.trial_max_tree_depth)
        try:
            forward_kernel.propose(smc_state.copy())
        finally:
            forward_kernel.max_tree_depth = depth

    def _set(self, forward_kernel, step, num_steps=None):
        if self.kind == "rw":
            forward_kernel.set_scale(step)
        else:
            forward_kernel.set_step_size(step)
        if num_steps is not None:
            forward_kernel.set_num_steps(num_steps)
