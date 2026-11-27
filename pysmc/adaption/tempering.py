"""Adaptation of the tempered sampler's moves: the metric and the number of moves.

Follows Buchholz, Chopin & Jacob, "Adaptive tuning of Hamiltonian Monte Carlo within sequential
Monte Carlo", arXiv:1808.07730 (v2, 2020), and the authors' code
(github.com/alexanderbuchholz/hsmc) where the paper gives no detail:

- the metric (Eq. 4): the HMC/NUTS inverse metric, or the RW step variance, is the weighted
  variance of the particles at the temperature of the move;
- the number of moves (Algorithm 3): the move is repeated until the particles have decorrelated
  from their positions before the first move.

Our additions, not in the paper: the metric is regularised towards a small constant, with weight
depending on the ESS; the correlations are weighted by the particles' weights (the paper uses
resampled, equally weighted particles); and the number of moves is capped (the code stops at a
fixed maximum, whose experimental values are the defaults, ``DEFAULT_MAX_MOVES``).

Under MPI, every adapted value represents the entire sample set across all ranks: the variance
and the correlations are computed with the executor's reductions, so every rank sets the same
metric and makes the same number of moves.
"""

import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor
from pysmc.proposal.utils import count_divergent

#: Default cap on the number of moves per temperature, by proposal, from the authors' code.
DEFAULT_MAX_MOVES = {"rw": 1000, "hmc": 100, "nuts": 100}


def _usable(positions, weights):
    """Weights of the particles with positive weight and finite positions, others zero."""
    ok = (weights > 0) & np.all(np.isfinite(positions), axis=1)
    return np.where(ok, weights, 0.0), ok


def weighted_variance(positions, weights, executor=None):
    """Weighted variance of each dimension of the particles, over all processes.

    Particles with zero weight or non-finite positions are left out, and the other weights are
    renormalised.

    Args:
        positions: Particle positions on this process, shape (N_local, dim).
        weights: Their normalised weights (summing to 1 over all processes), shape (N_local,).
        executor: Executor the sampler runs on. Defaults to a single process.

    Returns:
        The variance of each dimension, shape (dim,), the same on every process; or None if no
        particle is usable.
    """
    if executor is None:
        executor = SequentialExecutor()
    w, ok = _usable(positions, weights)
    total = executor.sum(np.sum(w))
    if not total > 0:
        return None
    x = np.where(ok[:, None], positions, 0.0)
    mean = executor.weighted_sum(x, w) / total
    return executor.weighted_sum(np.where(ok[:, None], (x - mean) ** 2, 0.0), w) / total


def weighted_correlation(a, b, weights, executor=None):
    """Weighted correlation, across the particles, between ``a`` and ``b`` in each dimension.

    A dimension whose correlation is undefined or non-finite gets correlation 1: the particles
    haven't been shown to decorrelate there. The correlation is undefined where ``a`` or ``b``
    doesn't vary, which includes a variance at the level of rounding error relative to the
    mean (as when every particle sits at the same point).

    Args:
        a, b: Per-particle values on this process, shape (N_local, dim).
        weights: Normalised weights of the particles, shape (N_local,).
        executor: Executor the sampler runs on. Defaults to a single process.

    Returns:
        The correlation of each dimension, shape (dim,), the same on every process.
    """
    if executor is None:
        executor = SequentialExecutor()
    w, ok = _usable(np.concatenate([a, b], axis=1), weights)
    total = executor.sum(np.sum(w))
    if not total > 0:
        return np.ones(np.shape(a)[1])
    a = np.where(ok[:, None], a, 0.0)
    b = np.where(ok[:, None], b, 0.0)
    mean_a = executor.weighted_sum(a, w) / total
    mean_b = executor.weighted_sum(b, w) / total
    da, db = a - mean_a, b - mean_b
    cov = executor.weighted_sum(np.where(ok[:, None], da * db, 0.0), w) / total
    var_a = executor.weighted_sum(np.where(ok[:, None], da**2, 0.0), w) / total
    var_b = executor.weighted_sum(np.where(ok[:, None], db**2, 0.0), w) / total
    with np.errstate(divide="ignore", invalid="ignore"):
        corr = cov / np.sqrt(var_a * var_b)
    varies = (var_a > _rounding_variance(mean_a)) & (var_b > _rounding_variance(mean_b))
    return np.where(varies & np.isfinite(corr), corr, 1.0)


def _rounding_variance(mean):
    """A variance at the level of rounding error for values of size ``mean``."""
    return (64 * np.finfo(float).eps * np.maximum(np.abs(mean), 1.0)) ** 2


def _decorrelation_summary(x):
    """The summary f(x) = x + x^2, componentwise, whose correlations Algorithm 3 tracks."""
    return x + x**2


def _check_fraction(value, name):
    if isinstance(value, bool) or not np.isscalar(value) or not 0 < value < 1:
        raise ValueError(f"{name} must be a number in (0, 1), got {value!r}.")
    return float(value)


def _check_count(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


class TemperingAdaptation:
    """Sets the metric and runs the moves of a tempered SMC iteration.

    At each temperature, after the particles have been reweighted (and resampled, if needed),
    :meth:`adapt` sets the forward kernel's metric from the weighted particles, and
    :meth:`move` moves them, once, a fixed number of times, or until they decorrelate.

    Metric (Eq. 4). The weighted variance Sigma of the particles becomes the HMC/NUTS inverse
    metric M^-1 (so M = diag(Sigma)^-1), or the RW step variance. It is regularised towards
    ``floor`` with weight depending on the ESS n, as Stan regularises its adapted metric:
    ``(n / (n + shrinkage)) * Sigma + floor * shrinkage / (n + shrinkage)``. This keeps a cloud
    collapsed in one dimension from giving a zero variance (our addition; the paper does
    none). If no particle is usable, the metric is left as it was.

    Number of moves (Algorithm 3). With ``moves="adaptive"``, after move m the correlation
    rho_m(j), across the particles, between f(x)_j before and after the move is computed for
    each dimension j, with f(x) = x + x^2. The moves stop once at least ``1 -
    decorrelation_fraction`` of the dimensions have prod_{l<=m} rho_l(j) below
    ``decorrelation_threshold`` (the paper's defaults: 90% of the dimensions below 0.1), or after
    ``max_moves`` moves. The correlations use the particles' weights (our addition).

    Args:
        forward_kernel: The sampler's proposal, with ``propose`` and ``set_metric``.
        executor: Executor the sampler runs on. Defaults to a single process.
        adapt_metric: Whether to set the metric from the particles before the moves.
        moves: Moves per temperature: a positive integer, or ``"adaptive"``.
        max_moves: Cap on the number of moves with ``moves="adaptive"``.
        decorrelation_threshold: Threshold on the product of correlations.
        decorrelation_fraction: Fraction of the dimensions allowed to stay above the threshold.
        shrinkage: Pseudo-sample size of the metric's regularisation.
        floor: Value the metric is regularised towards.
        step_size_tuning: An object with ``tune(smc_state, forward_kernel)`` that sets the
            kernel's per-particle step sizes (or RW scales) after the metric, such as
            :class:`pysmc.adaption.PreTuning` or :class:`pysmc.adaption.FTTuning`; or None to
            keep the kernel's own. If it has ``observe(smc_state, forward_kernel)``, that is
            called after the first move at each temperature.

    Attributes:
        metric: The latest adapted variance, or None before the first adaptation.
        num_moves: Number of moves in the latest call to :meth:`move`.
        max_moves_hit: Whether the latest adaptive moves stopped at ``max_moves``.
        num_evaluations: Target evaluations (gradient evaluations for HMC and NUTS) of the
            latest moves, over all processes, from the proposal's ``last_cost``.
        num_divergent: Divergent moves among the latest moves, over all processes, from the
            proposal's ``last_divergent``.
    """

    def __init__(
        self,
        forward_kernel,
        executor=None,
        *,
        adapt_metric=True,
        moves=1,
        max_moves=100,
        decorrelation_threshold=0.1,
        decorrelation_fraction=0.1,
        shrinkage=5.0,
        floor=1e-3,
        step_size_tuning=None,
    ):
        if executor is None:
            executor = SequentialExecutor()
        if moves != "adaptive":
            moves = _check_count(moves, "moves")
        self.forward_kernel = forward_kernel
        self.executor = executor
        self.adapt_metric = bool(adapt_metric)
        self.moves = moves
        self.max_moves = _check_count(max_moves, "max_moves")
        self.decorrelation_threshold = _check_fraction(
            decorrelation_threshold, "decorrelation_threshold"
        )
        self.decorrelation_fraction = _check_fraction(
            decorrelation_fraction, "decorrelation_fraction"
        )
        if not shrinkage > 0 or not floor > 0:
            raise ValueError("shrinkage and floor must be positive.")
        self.shrinkage = float(shrinkage)
        self.floor = float(floor)
        self.step_size_tuning = step_size_tuning
        self.metric = None
        self.num_moves = 0
        self.max_moves_hit = False
        self.num_evaluations = 0
        self.num_divergent = 0

    def adapt(self, smc_state):
        """Set the forward kernel's metric from the weighted particles (if ``adapt_metric``),
        then its step sizes (if there is a ``step_size_tuning``)."""
        smc_state = self._adapt_metric(smc_state)
        if self.step_size_tuning is not None:
            smc_state = self.step_size_tuning.tune(smc_state, self.forward_kernel)
        return smc_state

    def _adapt_metric(self, smc_state):
        if not self.adapt_metric:
            return smc_state
        variance = weighted_variance(
            smc_state.positions, smc_state.normalised_weights, self.executor
        )
        if variance is None or not np.all(np.isfinite(variance)):
            return smc_state
        n = smc_state.ess
        metric = (n / (n + self.shrinkage)) * variance + self.floor * (
            self.shrinkage / (n + self.shrinkage)
        )
        self.forward_kernel.set_metric(metric)
        self.metric = np.array(metric, copy=True)
        return smc_state

    def move(self, smc_state):
        """Move the particles, as many times as ``moves`` says."""
        self.num_moves = 0
        self.num_evaluations = 0
        self.num_divergent = 0
        self.max_moves_hit = False

        if self.moves != "adaptive":
            for _ in range(self.moves):
                smc_state = self._move_once(smc_state)
            return smc_state

        weights = smc_state.normalised_weights
        before = _decorrelation_summary(smc_state.positions)
        product = np.ones(smc_state.positions.shape[1])
        while True:
            smc_state = self._move_once(smc_state)
            after = _decorrelation_summary(smc_state.positions)
            product = product * weighted_correlation(before, after, weights, self.executor)
            if np.mean(product < self.decorrelation_threshold) >= 1 - self.decorrelation_fraction:
                break
            if self.num_moves >= self.max_moves:
                self.max_moves_hit = True
                break
            before = after
        return smc_state

    def _move_once(self, smc_state):
        smc_state = self.forward_kernel.propose(smc_state)
        self.num_moves += 1
        self.num_evaluations += move_cost(self.forward_kernel, self.executor)
        self.num_divergent += count_divergent(self.forward_kernel, self.executor)
        # A tuning scheme that learns from past moves (FT) scores the first move of each
        # temperature, the first after the particles have been resampled
        observe = getattr(self.step_size_tuning, "observe", None)
        if self.num_moves == 1 and observe is not None:
            observe(smc_state, self.forward_kernel)
        return smc_state


def move_cost(forward_kernel, executor):
    """Target evaluations of the kernel's latest move over all processes, from ``last_cost``."""
    cost = getattr(forward_kernel, "last_cost", None)
    if cost is None:
        return 0
    return int(executor.sum(np.sum(cost)))
