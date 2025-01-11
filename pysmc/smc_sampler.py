import autograd.numpy as np

from abc import ABC, abstractmethod
from tqdm import tqdm
from time import time

from pysmc.executor.sequential import SequentialExecutor
from pysmc.resampling.multinomial import MultinomialResampling
from pysmc.weight_updater import WeightUpdater
from pysmc.recycling.none import NoRecycling
from pysmc.importance_sampling import estimate_moments


class SMCStatistics:
    def __init__(self, N, K, dim, executor):
        self.N = N
        self.K = K
        self.dim = dim
        self.executor = executor
        self.mean_estimate = np.zeros([K, dim])
        self.recycled_mean_estimate = np.zeros([K, dim])
        self.variance_estimate = np.zeros([K, dim])
        self.recycled_variance_estimate = np.zeros([K, dim])
        self.log_likelihood = np.zeros(K)
        self.resampled = [False] * (K)
        self.ess = np.zeros(K)
        self.recycling_constants = np.zeros(K)
        self.acceptance_rate = np.zeros(K)
        self.run_time = None

    def update(self, k, smc_state):
        self.mean_estimate[k], self.variance_estimate[k] = estimate_moments(smc_state, self.executor)
        self.ess[k] = smc_state.ess
        self.log_likelihood[k] = smc_state.log_normalising_constant
        self.recycling_constants[k] = smc_state.recycling_constant
        self.acceptance_rate[k] = 1.0
        self.resampled[k] = False


class SMCSampler:
    def __init__(self, target, forward_kernel, lkernel, recycling=NoRecycling(), executor=SequentialExecutor(), rng=np.random.default_rng()):
        self.target = target  # Target distribution
        self.forward_kernel = forward_kernel  # Forward kernel distribution
        self.lkernel = lkernel  # L-kernel distribution
        self.recycling = recycling  # Recycling scheme
        self.executor = executor # Executor (Sequential, MPI)
        self.rng = rng

        self.resample_method = MultinomialResampling(executor=self.executor, rng=self.rng)
        self.weight_updater = WeightUpdater(self.target, self.forward_kernel, self.lkernel, self.executor)

    def sample(self, smc_state, smc_statistics, num_iters, record_states=False, verbose=False):
        start_time = time()

        iterator = range(num_iters)
        iterator = tqdm(iterator, desc="Sampling") if self.executor.rank == 0 and verbose else iterator

        smc_states = []
        for k in iterator:
            smc_state, smc_statistics = self.step(k, smc_statistics, smc_state)

            if record_states:
                smc_states.append(smc_state)

        # Recycle mean and variance estimates
        smc_statistics = self.recycling.recycle_mean(smc_statistics)
        smc_statistics = self.recycling.recycle_variance(smc_statistics)

        smc_statistics.run_time = time() - start_time

        return smc_states if record_states else smc_state, smc_statistics

    def step(self, k, smc_statistics, smc_state):
        # Resample if needed
        smc_state = self.resample_method.resample_if_required(smc_state)

        # Propose new particles
        smc_state = self.forward_kernel.propose(smc_state)

        # Update weights
        smc_state = self.weight_updater.update(smc_state)

        # Calculate recycling constant
        smc_state = self.recycling.calculate_constant(smc_state)

        # Estimate moments and diagnostics
        smc_statistics.update(k, smc_state)

        return smc_state, smc_statistics
