import autograd.numpy as np

from tqdm import tqdm

from pysmc.smc_base import SMCBase
from pysmc.importance_sampling import estimate_moments


class SMCSampler(SMCBase):
    def sample(self, smc_state, num_iters, verbose=False):
        for k in tqdm(range(num_iters), "Sampling"):
            # Resample if needed
            smc_state = self.resample_method.resample_if_required(smc_state)

            # Propose new particles
            smc_state = self.forward_kernel.propose(smc_state)

            # Update weights
            smc_state = self.weight_updater.update(smc_state)

            # TO DO: Estimate moments

        return smc_state
