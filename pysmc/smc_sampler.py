import autograd.numpy as np

from time import time

from pysmc.smc_base import SMCBase
from pysmc.importance_sampling import estimate_moments


class SMCSampler(SMCBase):
    def sample(self, num_iters, verbose=False):

        start_time = time()

        old_smc_state = self.smc_state.copy()

        for k in range(num_iters):
            print(F"SMC Iteration: {k}; ESS: {old_smc_state.ess}")
            # Resample if needed
            new_smc_state = self.resample_method.resample_if_required(old_smc_state)

            # Propose new particles
            new_smc_state = self.forward_kernel.propose(new_smc_state)

            # Update weights
            new_smc_state = self.weight_updater.update(old_smc_state, new_smc_state)

            # TO DO: Estimate moments

            old_smc_state = new_smc_state.copy()

        # Set final state
        self.smc_state = new_smc_state
