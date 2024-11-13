import autograd.numpy as np

from tqdm import tqdm
from time import time

from pysmc.smc_base import SMCBase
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
        self.phi = np.zeros(K)
        self.recycling_constants = np.zeros(K)
        self.acceptance_rate = np.zeros(K)
        self.run_time = None

    def update(self, k, smc_state):
        self.mean_estimate[k], self.variance_estimate[k] = estimate_moments(smc_state)
        self.ess[k] = smc_state.ess
        self.log_likelihood[k] = smc_state.log_normalising_constant
        self.recycling_constants[k] = smc_state.recycling_constant
        self.phi[k] = smc_state.phi
        self.acceptance_rate[k] = 1.0
        self.resampled[k] = False


class SMCSampler(SMCBase):
    def sample(self, smc_state, num_iters, verbose=False):
        smc_statistics = SMCStatistics(smc_state.num_particles, num_iters, self.target.dim, self.executor)

        start_time = time()
        for k in tqdm(range(num_iters), "Sampling"):
            # Set SMC iteration
            smc_state.k = k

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

        # Recycle mean and variance estimates
        smc_statistics = self.recycling.recycle_mean(smc_statistics)
        smc_statistics = self.recycling.recycle_variance(smc_statistics)

        smc_statistics.run_time = time() - start_time

        return smc_statistics
