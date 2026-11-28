"""FT tuning of the tempered sampler's step sizes, numbers of steps and RW scales.

Follows Buchholz, Chopin & Jacob, "Adaptive tuning of Hamiltonian Monte Carlo within sequential
Monte Carlo", arXiv:1808.07730 (v2, 2020): Section 3.2 and Algorithm 5, after Fearnhead & Taylor
(2013), "An adaptive sequential Monte Carlo sampler", Bayesian Analysis 8(2), with details the
paper leaves out taken from the authors' code (github.com/alexanderbuchholz/hsmc).

Each particle carries tuning values: a step size and number of leapfrog steps for HMC, a step
size for NUTS, a scale for RW. At every temperature:

1. **Score** the first move after resampling (as the code does): each particle's squared jump, in
   units of the particles' spread, times the move's acceptance probability, divided by its cost
   (Eq. 6; the cost is L for HMC, 1 for RW, and the leapfrog steps taken for NUTS).
2. **Resample** the tuning values for the next temperature from all N scored values, with
   probabilities proportional to their scores, drawing afresh for every particle (Algorithm 5).
3. **Perturb** them: the step size or scale by a normal with standard deviation 0.015 (absolute,
   the paper's default), truncated to stay positive; and L by -1, 0 or +1 with probability 1/3
   each, kept within [1, 200] (the code's bounds).

At the first temperature, before any move has been scored, the values are drawn from their
initial distribution: the step size from U(0, 0.1) (U(0, 0.01) above 70 dimensions) for HMC and
NUTS, L from {1, ..., 24} (the code's randint(1, 25)), and the RW scale from U(0, 1).

From the authors' code: scoring the first move after resampling, the L bounds, the initial L
range and the smaller initial step size above 70 dimensions; and running RW through the same
scheme, with L fixed at 1 and the same perturbation of its scale. Ours: the NUTS version; a
perturbation truncated to stay positive (the code clips at 0, so a step size can become 0);
and weighting the draws by the particles' weights at scoring, since PySMC does not resample
every iteration.

The scored values form a pool that is gathered from every rank, so under MPI every particle's
values are drawn from the whole sample set. Because the values are drawn afresh from the pool for
every particle, the pool does not need to follow the particles when they are resampled.
"""

import autograd.numpy as np

from pysmc.adaption.pretuning import draw_from_scores
from pysmc.executor.base import gather_all
from pysmc.executor.sequential import SequentialExecutor
from pysmc.random import Site, as_particle_random


def _check_positive_float(value, name):
    if isinstance(value, bool) or not np.isscalar(value) or not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be a positive number, got {value!r}.")
    return float(value)


def _check_positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


def perturb_positive(values, sd, draws):
    """``values`` plus normal noise with standard deviation ``sd``, truncated to (0, inf); one
    per particle of ``draws``."""
    values = np.asarray(values, dtype=float)
    draw = draws.truncated_normal(Site.FT_STEP_PERTURB, values, sd, 0.0)
    # The inverse CDF can round to the bound itself; keep the values positive.
    return np.where(draw > 0, draw, np.nextafter(0.0, 1.0))


def perturb_num_steps(num_steps, low, high, draws):
    """``num_steps`` moved by -1, 0 or +1 with probability 1/3 each, kept within [low, high];
    one per particle of ``draws``."""
    num_steps = np.asarray(num_steps, dtype=int)
    return np.clip(num_steps + draws.integers(Site.FT_NUM_STEPS_PERTURB, -1, 2), low, high)


class FTTuning:
    """Tunes each particle's step size (and HMC number of steps, or RW scale) from past moves.

    See the module docstring for the method. The tempering adaptation calls :meth:`tune` before
    each temperature's moves, to set the forward kernel's per-particle values, and
    :meth:`observe` after the first of them, to score it.

    Args:
        kind: ``"rw"``, ``"hmc"`` or ``"nuts"`` (see
            :func:`pysmc.adaption.pretuning.proposal_kind`).
        dim: Dimension of the target.
        executor: Executor the sampler runs on. Defaults to a single process.
        rng: Keyed random numbers (a :class:`~pysmc.random.ParticleRandom`, or a seed or
            Generator for one) for the initial values, draws and perturbations.
        initial_max: Upper end of the initial step sizes (or RW scales), drawn from
            U(0, initial_max). Defaults to 1 for RW, and for HMC and NUTS to 0.1, or 0.01
            above 70 dimensions.
        initial_num_steps: Largest initial HMC number of steps, drawn from
            {1, ..., initial_num_steps} (default 24).
        step_size_sd: Standard deviation of the step size (or scale) perturbation (default
            0.015).
        min_num_steps, max_num_steps: Bounds on the HMC number of steps (default 1 and 200).

    Attributes:
        last: Summary of the latest :meth:`tune` call, with the same keys as
            :class:`pysmc.adaption.PreTuning`'s (``trial_max``, ``fitted`` and ``max_num_steps``
            are NaN, and ``num_trial_evaluations`` 0, since FT makes no trial moves), plus
            ``mean_score``, the weighted mean score of the moves the values were drawn from
            (NaN at the first temperature).
        pool: The latest scored values over all processes, for diagnostics: ``step``,
            ``num_steps`` (HMC, else None) and ``score`` (scores times the particles' weights),
            or None before the first move is scored.
        last_index: Each local particle's index into ``pool`` in the latest :meth:`tune` call,
            or None if the values came from the initial distribution.
    """

    def __init__(
        self,
        kind,
        dim,
        executor=None,
        rng=None,
        *,
        initial_max=None,
        initial_num_steps=24,
        step_size_sd=0.015,
        min_num_steps=1,
        max_num_steps=200,
    ):
        if kind not in ("rw", "hmc", "nuts"):
            raise ValueError(f"kind must be 'rw', 'hmc' or 'nuts', got {kind!r}.")
        if executor is None:
            executor = SequentialExecutor()
        if initial_max is None:
            initial_max = 1.0 if kind == "rw" else (0.1 if dim <= 70 else 0.01)
        self.kind = kind
        self.executor = executor
        self.rng = as_particle_random(rng)
        self.initial_max = _check_positive_float(initial_max, "initial_max")
        self.step_size_sd = _check_positive_float(step_size_sd, "step_size_sd")
        self.min_num_steps = _check_positive_int(min_num_steps, "min_num_steps")
        self.max_num_steps = _check_positive_int(max_num_steps, "max_num_steps")
        self.initial_num_steps = _check_positive_int(initial_num_steps, "initial_num_steps")
        if not self.min_num_steps <= self.initial_num_steps <= self.max_num_steps:
            raise ValueError(
                "Need min_num_steps <= initial_num_steps <= max_num_steps, got "
                f"{self.min_num_steps}, {self.initial_num_steps}, {self.max_num_steps}."
            )
        self.pool = None
        self.last = None
        self.last_index = None

    def tune(self, smc_state, forward_kernel):
        """Set the forward kernel's per-particle values for this temperature's moves."""
        fallback = False
        mean_score = np.nan
        self.last_index = None
        draws = self.rng.draws(smc_state.particle_ids)
        if self.pool is None:
            # First temperature: nothing scored yet, so draw from the initial distribution
            step = self.initial_max * draws.uniform(Site.FT_INIT_STEP)  # in (0, initial_max)
            num_steps = (
                draws.integers(
                    Site.FT_INIT_NUM_STEPS, self.min_num_steps, self.initial_num_steps + 1
                )
                if self.kind == "hmc"
                else None
            )
        else:
            # Resample from the scored pool, then perturb
            index, fallback = draw_from_scores(self.pool["score"], draws, Site.FT_POOL)
            self.last_index = index
            step = perturb_positive(self.pool["step"][index], self.step_size_sd, draws)
            num_steps = None
            if self.kind == "hmc":
                num_steps = perturb_num_steps(
                    self.pool["num_steps"][index], self.min_num_steps, self.max_num_steps, draws
                )
            mean_score = self.pool["mean_score"]

        if self.kind == "rw":
            forward_kernel.set_scale(step)
        else:
            forward_kernel.set_step_size(step)
        if num_steps is not None:
            forward_kernel.set_num_steps(num_steps)

        weights = np.asarray(smc_state.normalised_weights, dtype=float)
        executor = self.executor
        step_mean = float(executor.weighted_sum(step, weights))
        step_sd = float(np.sqrt(executor.weighted_sum((step - step_mean) ** 2, weights)))
        self.last = {
            "trial_max": np.nan,
            "fitted": np.nan,
            "max_num_steps": np.nan,
            "step_size_mean": step_mean,
            "step_size_sd": step_sd,
            "num_steps_mean": (
                float(executor.weighted_sum(num_steps.astype(float), weights))
                if num_steps is not None
                else np.nan
            ),
            "num_trial_evaluations": 0,
            "fallback": fallback,
            "mean_score": mean_score,
        }
        return smc_state

    def observe(self, smc_state, forward_kernel):
        """Score the move just made, and keep the scored values for the next temperature."""
        start = smc_state.positions_old
        spread = forward_kernel.variance if self.kind == "rw" else forward_kernel.inv_metric
        probability = np.asarray(forward_kernel.last_acceptance_probability, dtype=float)
        cost = np.asarray(forward_kernel.last_cost, dtype=float)
        with np.errstate(over="ignore", invalid="ignore"):
            jump = np.sum((forward_kernel.last_proposed_positions - start) ** 2 / spread, axis=1)
            score = jump * probability / np.maximum(cost, 1.0)
        score = np.where(np.isfinite(score), score, 0.0)

        if self.kind == "rw":
            step = np.broadcast_to(np.asarray(forward_kernel.scale, dtype=float), score.shape)
        else:
            step = np.asarray(forward_kernel.last_step_size, dtype=float)  # after any jitter
        weights = np.asarray(smc_state.normalised_weights, dtype=float)
        executor = self.executor
        self.pool = {
            "step": gather_all(step, executor),
            "num_steps": (
                gather_all(forward_kernel.last_num_steps, executor) if self.kind == "hmc" else None
            ),
            "score": gather_all(score * weights, executor),
            "mean_score": float(executor.weighted_sum(score, weights)),
        }
