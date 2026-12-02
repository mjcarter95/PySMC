import autograd.numpy as np

from pysmc.recycling.base import RecyclingBase


class NoRecycling(RecyclingBase):
    """No recycling: the "recycled" estimate at iteration k is iteration k's own estimate."""

    def calculate_constant(self, smc_state):
        return smc_state

    def recycle_mean(self, smc_statistics):
        smc_statistics.recycled_mean_estimate = np.array(smc_statistics.mean_estimate, copy=True)
        return smc_statistics

    def recycle_variance(self, smc_statistics):
        smc_statistics.recycled_variance_estimate = np.array(
            smc_statistics.variance_estimate, copy=True
        )
        return smc_statistics
