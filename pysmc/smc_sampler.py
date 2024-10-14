import autograd.numpy as np

from tqdm import tqdm
from time import time

from pysmc.smc_base import SMCBase
from pysmc.importance_sampling import estimate_moments
from pysmc.state import SMCStatistics


class SMCSampler(SMCBase):
    def sample(self, smc_state, num_iters, verbose=False):
        smc_statistics = SMCStatistics(smc_state.num_particles, num_iters, self.target.dim)

        start_time = time()
        for k in tqdm(range(num_iters), "Sampling"):
            # Resample if needed
            smc_state = self.resample_method.resample_if_required(smc_state)

            # Propose new particles
            smc_state = self.forward_kernel.propose(smc_state)

            # Update weights
            smc_state = self.weight_updater.update(smc_state)

            # Estimate moments and diagnostics
            smc_statistics.update(k, smc_state)

        smc_statistics.run_time = time() - start_time

        return smc_statistics
