import autograd.numpy as np

from pysmc.recycling.base import RecyclingBase


class NCRecycling(RecyclingBase):
    """Normalising-constant recycling

    Weights the estimate from iteration k by the sampler's estimate of the target's normalising
    constant at that iteration, lambda_k proportional to Z_hat_k. Iterations whose particles
    cover the target poorly typically give a smaller Z_hat_k, so they get less weight.

    The constant is log Z_hat_k = logsumexp(log_weights), using the convention that the stored log
    weights sum (on the natural scale) to the normalising-constant estimate. For the tempered
    sampler, the recorded state at each temperature is reweighted to the final target before the
    constant is calculated, so Z_hat_k estimates the final target's normalising constant too.
    """

    log_constants = True

    def calculate_constant(self, smc_state):
        """Set ``smc_state.recycling_constant`` to log Z_hat_k."""

        index = ~np.isneginf(smc_state.log_weights)
        smc_state.recycling_constant = self.executor.logsumexp(smc_state.log_weights, where=index)

        return smc_state
