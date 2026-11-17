import autograd.numpy as np
from scipy.stats import multivariate_normal

from pysmc.recycling.base import RecyclingBase


class BNCRecycling(RecyclingBase):
    """Bias Normalising Constant

    Recycle samples generated at all iterations of the SMC sampler using
    the bias normalising constant recycling scheme. See [1] for details.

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

        if smc_state.k == 0:
            index = ~np.isneginf(smc_state.log_weights)
            smc_state.recycling_constant = self.executor.logsumexp(smc_state.log_weights[index])
        else:
            lpdf = smc_state.target.logpdf(smc_state.positions)
            if not hasattr(self, "dist"):
                self.dist = multivariate_normal(
                    mean=np.zeros(smc_state.target.dim), cov=np.eye(smc_state.target.dim)
                )
            qlpdf = self.dist.logpdf(smc_state.positions - smc_state.positions_old)
            adjusted_weights = lpdf - qlpdf + smc_state.normalised_weights_old
            index = ~np.isneginf(adjusted_weights)
            smc_state.recycling_constant = self.executor.logsumexp(adjusted_weights[index])

        return smc_state
