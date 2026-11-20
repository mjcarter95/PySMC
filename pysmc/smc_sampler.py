from time import time

import numpy as np
from tqdm import tqdm

from pysmc.executor.sequential import SequentialExecutor
from pysmc.importance_sampling import estimate_moments
from pysmc.recycling.none import NoRecycling
from pysmc.resampling.multinomial import MultinomialResampling
from pysmc.weight_updater import WeightUpdater


def mean_acceptance(smc_state, executor):
    """Mean of the per-particle acceptance over all particles on all processes."""
    return executor.sum(np.sum(smc_state.acceptance_rate)) / smc_state.num_particles


class SMCStatistics:
    """Per-iteration estimates and diagnostics of an SMC run.

    ``acceptance_rate[k]`` is the mean, over all particles, of the probability that a particle's
    move at iteration k was taken: the accept/reject outcome for RW and HMC with accept/reject,
    NUTS's own acceptance statistic, and 1 for the unadjusted RW and HMC proposals, whose moves
    are always taken. ``resampled[k]`` is whether the particles were resampled since the
    previous iteration's estimates. ``states`` is the list of per-iteration states when the run
    recorded them (``record_states=True``), and None otherwise.
    """

    def __init__(self, N, dim, executor):
        self.N = N
        self.K = 0
        self.dim = dim
        self.executor = executor
        self.mean_estimate = np.zeros((0, dim))
        self.recycled_mean_estimate = np.zeros((0, dim))
        self.variance_estimate = np.zeros((0, dim))
        self.recycled_variance_estimate = np.zeros((0, dim))
        self.log_normalising_constant = np.zeros(0)
        self.resampled = np.zeros(0, dtype=bool)
        self.ess = np.zeros(0)
        self.recycling_constants = np.zeros(0)
        self.acceptance_rate = np.zeros(0)
        self.states = None
        self.run_time = None

    def update(self, smc_state):
        mean, variance = estimate_moments(smc_state, self.executor)

        self.mean_estimate = np.concatenate([self.mean_estimate, mean[np.newaxis, :]], axis=0)
        self.variance_estimate = np.concatenate(
            [self.variance_estimate, variance[np.newaxis, :]], axis=0
        )
        self.ess = np.concatenate([self.ess, [smc_state.ess]])
        self.log_normalising_constant = np.concatenate(
            [self.log_normalising_constant, [smc_state.log_normalising_constant]]
        )
        self.recycling_constants = np.concatenate(
            [self.recycling_constants, [smc_state.recycling_constant]]
        )
        self.acceptance_rate = np.concatenate(
            [self.acceptance_rate, [mean_acceptance(smc_state, self.executor)]]
        )
        self.resampled = np.concatenate([self.resampled, [smc_state.resampled]])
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

        # Update weights
        smc_state = self.weight_updater.update(smc_state)

        # Calculate recycling constant
        smc_state = self.recycling.calculate_constant(smc_state)

        # Estimate moments and diagnostics
        smc_statistics.update(smc_state)

        return smc_state, smc_statistics
