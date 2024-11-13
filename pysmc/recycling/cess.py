import autograd.numpy as np

from pysmc.recycling.base import RecyclingBase


class CESSRecycling(RecyclingBase):
    """Conditional Effective Sample Size Recycling

    Recycle samples generated at all iterations of the SMC sampler using
    the conditional effective sample size (CESS) recycling scheme. See [1] for details.

    [1] 
    """

    def calculate_constant(self, smc_state):
        """
        Description:
            Calculate the CESS recycling constant.

        Args:
            wn: Normalised importance weights.
            wn_old: Normalised importance weights from the previous iteration.

        Returns:
            ess_constant: Constant used in the ESS recycling scheme.
        """

        index = ~np.isneginf(smc_state.log_weights)

        if smc_state.k == 0:
            smc_state.recycling_constant = (
                1 / self.executor.reduce(
                    self.executor.sum(np.square(smc_state.normalised_weights))
                )
            )

        else:
            numerator = self.executor.reduce(
                np.square(
                    self.executor.sum(
                        smc_state.normalised_weights_old[index] * np.exp(smc_state.log_weights[index])
                    )
                )
            )
            denominator = self.executor.reduce(
                self.executor.sum(
                    np.square(smc_state.normalised_weights_old[index])
                    * np.square(np.exp(smc_state.log_weights[index]))
                )
            )

        return smc_state
