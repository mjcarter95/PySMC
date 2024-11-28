import autograd.numpy as np

from pysmc.recycling.base import RecyclingBase


class NCRecycling(RecyclingBase):
    """Normalising Constant

    Recycle samples generated at all iterations of the SMC sampler using
    the normalising constant recycling scheme. See [1] for details.

    [1] 
    """

    def calculate_constant(self, smc_state):
        """
        Description:
            Calculate the ESS recycling constant.

        Args:
            wn: Normalised importance weights.

        Returns:
            ess_constant: Constant used in the ESS recycling scheme.
        """

        index = ~np.isneginf(smc_state.log_weights)
        smc_state.recycling_constant = self.executor.logsumexp(smc_state.log_weights[index])

        return smc_state
