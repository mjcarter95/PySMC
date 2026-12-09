from time import time

import numpy as np
from tqdm import tqdm

from pysmc.executor.sequential import SequentialExecutor
from pysmc.importance_sampling import estimate_moments
from pysmc.postprocessing.distinct import num_distinct
from pysmc.postprocessing.pareto import pareto_khat_of_state
from pysmc.proposal.utils import count_divergent
from pysmc.recycling.none import NoRecycling
from pysmc.resampling.multinomial import MultinomialResampling
from pysmc.weight_updater import WeightUpdater


def mean_acceptance(smc_state, executor):
    """Mean of the per-particle acceptance over all particles on all processes."""
    return executor.sum(np.sum(smc_state.acceptance_rate)) / smc_state.num_particles


def _per_iteration(name, doc):
    """A statistic with one entry per iteration, stored in a buffer that grows by doubling."""

    def get(self):
        return self._buffers[name][: self.K]

    def set(self, value):
        self._buffers[name] = np.array(value, copy=True)

    return property(get, set, doc=doc)


class SMCStatistics:
    """Per-iteration estimates and diagnostics of an SMC run.

    ``acceptance_rate[k]`` is the mean, over all particles, of the probability that a particle's
    move at iteration k was taken: the accept/reject outcome for RW and HMC with accept/reject,
    NUTS's own acceptance statistic, and 1 for the unadjusted RW and HMC proposals, whose moves
    are always taken. ``resampled[k]`` is whether the particles were resampled since the
    previous iteration's estimates. ``states`` is the list of per-iteration states when the run
    recorded them (``record_states=True``), and None otherwise. ``pareto_k[k]`` is the Pareto
    k-hat of the importance weights at iteration k (see :mod:`pysmc.postprocessing.pareto`) when
    the statistics were created with ``pareto_k=True``, and NaN otherwise. ``num_divergent[k]``
    is the number of divergent moves at iteration k, over all particles on all processes (see
    the proposals' ``last_divergent``: HMC and NUTS trajectories that diverged, never RW).
    ``num_distinct[k]`` is the number of distinct particles after iteration k, over all
    processes: copies left by resampling count once (see :mod:`pysmc.postprocessing.distinct`).
    It is recorded when the statistics were created with ``distinct_particles=True``, and NaN
    otherwise. With the adaptive sampler, the first ``adaption_K`` iterations are its warm-up's.

    Divergences are expected early in a run, while particles are far from where the step size
    and metric suit. A high count in the final iterations means the step size is too large, the
    metric is wrong, or part of the target can't be explored: try a smaller step size, adapting
    the metric, or a reparameterisation.

    The per-iteration arrays live in buffers that double in size when full, so recording K
    iterations costs O(K) rather than the O(K^2) of growing an array every iteration; the number
    of iterations isn't known in advance (the adaptive warm-up adds its own). Each attribute
    returns the first ``K`` entries, as a view of its buffer.
    """

    mean_estimate = _per_iteration("mean_estimate", "Mean estimate at each iteration, (K, dim).")
    variance_estimate = _per_iteration(
        "variance_estimate", "Variance estimate at each iteration, (K, dim)."
    )
    log_normalising_constant = _per_iteration(
        "log_normalising_constant", "Estimate of log Z at each iteration, (K,)."
    )
    resampled = _per_iteration("resampled", "Whether the particles were resampled, (K,).")
    ess = _per_iteration("ess", "Effective sample size at each iteration, (K,).")
    recycling_constants = _per_iteration(
        "recycling_constants", "Recycling constant of each iteration, (K,)."
    )
    acceptance_rate = _per_iteration(
        "acceptance_rate", "Mean acceptance probability at each iteration, (K,)."
    )
    pareto_k = _per_iteration(
        "pareto_k", "Pareto k-hat of the importance weights at each iteration, (K,)."
    )
    num_divergent = _per_iteration(
        "num_divergent", "Number of divergent moves at each iteration, over all processes, (K,)."
    )
    num_distinct = _per_iteration(
        "num_distinct", "Number of distinct particles after each iteration (NaN if not recorded)."
    )

    def __init__(self, N, dim, executor, capacity=64, pareto_k=False, distinct_particles=True):
        self.N = N
        self.K = 0
        self.dim = dim
        self.executor = executor
        self.track_pareto_k = pareto_k
        self.track_distinct = distinct_particles
        self._buffers = {
            "mean_estimate": np.zeros((capacity, dim)),
            "variance_estimate": np.zeros((capacity, dim)),
            "log_normalising_constant": np.zeros(capacity),
            "resampled": np.zeros(capacity, dtype=bool),
            "ess": np.zeros(capacity),
            "recycling_constants": np.zeros(capacity),
            "acceptance_rate": np.zeros(capacity),
            "pareto_k": np.full(capacity, np.nan),
            "num_divergent": np.zeros(capacity, dtype=int),
            "num_distinct": np.full(capacity, np.nan),
        }
        self.recycled_mean_estimate = np.zeros((0, dim))
        self.recycled_variance_estimate = np.zeros((0, dim))
        self.states = None
        self.run_time = None

    def _make_room(self):
        """Double every buffer that is full."""
        for name, buffer in self._buffers.items():
            if len(buffer) <= self.K:
                fill = np.nan if name in ("pareto_k", "num_distinct") else 0
                grown = np.full((max(2 * len(buffer), 1), *buffer.shape[1:]), fill, buffer.dtype)
                grown[: len(buffer)] = buffer
                self._buffers[name] = grown

    def update(self, smc_state, num_divergent=0):
        """Record an iteration's estimates and diagnostics.

        Args:
            smc_state: State after the iteration's move and reweighting.
            num_divergent: Number of divergent moves of the iteration, over all processes.
        """
        mean, variance = estimate_moments(smc_state, self.executor)

        self._make_room()
        k, buffers = self.K, self._buffers
        buffers["mean_estimate"][k] = mean
        buffers["variance_estimate"][k] = variance
        buffers["ess"][k] = smc_state.ess
        buffers["log_normalising_constant"][k] = smc_state.log_normalising_constant
        buffers["recycling_constants"][k] = smc_state.recycling_constant
        buffers["acceptance_rate"][k] = mean_acceptance(smc_state, self.executor)
        buffers["resampled"][k] = smc_state.resampled
        buffers["num_divergent"][k] = num_divergent
        if self.track_pareto_k:
            buffers["pareto_k"][k] = pareto_khat_of_state(smc_state, self.executor)
        if self.track_distinct:
            buffers["num_distinct"][k] = num_distinct(smc_state.positions, self.executor)
        self.K += 1


class SMCSampler:
    def __init__(
        self,
        target,
        forward_kernel,
        lkernel,
        recycling=None,
        executor=None,
        rng=None,
        resampling_threshold=0.5,
    ):
        if recycling is None:
            recycling = NoRecycling()
        if executor is None:
            executor = SequentialExecutor()
        if rng is None:
            rng = np.random.default_rng()
        self.target = target  # Target distribution
        self.forward_kernel = forward_kernel  # Forward kernel distribution
        self.lkernel = lkernel  # L-kernel distribution
        self.recycling = recycling  # Recycling scheme
        self.executor = executor  # Executor (Sequential, MPI)
        self.rng = rng

        self.resample_method = MultinomialResampling(
            resampling_threshold=resampling_threshold, executor=self.executor, rng=self.rng
        )
        self.weight_updater = WeightUpdater(
            self.target, self.forward_kernel, self.lkernel, self.executor
        )

    def sample(self, smc_state, smc_statistics, num_iters, record_states=False, verbose=False):
        """Run ``num_iters`` iterations from ``smc_state``.

        Returns:
            The final state and the statistics. With ``record_states=True``, a copy of the
            state after each iteration is stored on ``smc_statistics.states``.
        """
        start_time = time()

        iterator = range(num_iters)
        iterator = (
            tqdm(iterator, desc="Sampling") if self.executor.rank == 0 and verbose else iterator
        )

        smc_states = []
        for k in iterator:
            smc_state, smc_statistics = self.step(k, smc_statistics, smc_state)

            if record_states:
                smc_states.append(smc_state.copy())

        # Recycle mean and variance estimates
        smc_statistics = self.recycling.recycle_mean(smc_statistics)
        smc_statistics = self.recycling.recycle_variance(smc_statistics)

        smc_statistics.run_time = time() - start_time
        if record_states:
            smc_statistics.states = smc_states

        return smc_state, smc_statistics

    def step(self, k, smc_statistics, smc_state):
        # Resample if needed
        smc_state, _ = self.resample_method.resample_if_required(smc_state)

        # Propose new particles
        smc_state = self.forward_kernel.propose(smc_state)
        num_divergent = count_divergent(self.forward_kernel, self.executor)

        # Update weights
        smc_state = self.weight_updater.update(smc_state)

        # Calculate recycling constant
        smc_state = self.recycling.calculate_constant(smc_state)

        # Estimate moments and diagnostics
        smc_statistics.update(smc_state, num_divergent)

        return smc_state, smc_statistics
