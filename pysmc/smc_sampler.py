import autograd.numpy as np

from tqdm import tqdm

from pysmc.smc_base import SMCBase
from pysmc.importance_sampling import estimate_moments


class SMCSampler(SMCBase):
    def sample(self, initial_state, num_iters, verbose=False):
        new_smc_state = initial_state.copy()

        for k in tqdm(range(num_iters), "Sampling"):
            old_smc_state = new_smc_state.copy()

            # Resample if needed
            new_smc_state = self.resample_method.resample_if_required(old_smc_state)

            # Propose new particles
            new_smc_state = self.forward_kernel.propose(new_smc_state)

            # Update weights
            new_smc_state = self.weight_updater.update(old_smc_state, new_smc_state)

            # TO DO: Estimate moments

        # Set final state
        return new_smc_state
