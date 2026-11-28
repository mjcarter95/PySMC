import numpy as np

from pysmc.recycling.base import RecyclingBase


class CESSRecycling(RecyclingBase):
    """Conditional Effective Sample Size Recycling

    Recycle samples generated at all iterations of the SMC sampler, weighting the estimate from
    iteration n by the conditional effective sample size (CESS) of its incremental weights [1]:

        CESS_n = N (sum_i W_{n-1}^i w_n^i)^2 / sum_i W_{n-1}^i (w_n^i)^2,

    where W_{n-1} are the normalised weights after resampling at iteration n-1 and w_n the
    incremental weights. Since W_n^i ∝ W_{n-1}^i w_n^i, this simplifies to

        CESS_n = N / sum_i (W_n^i)^2 / W_{n-1}^i,

    which only needs the normalised weights and is invariant to the scale of w_n. When the
    previous weights are uniform (e.g. after resampling) the CESS equals the ESS.

    [1] Zhou, Y., Johansen, A. M. and Aston, J. A. D. (2016). Toward automatic model comparison:
    an adaptive sequential Monte Carlo approach. Journal of Computational and Graphical
    Statistics, 25(3), 701-726.
    """

    def calculate_constant(self, smc_state):
        """
        Description:
            Calculate the CESS recycling constant.

        Args:
            smc_state: SMC state holding the current (`normalised_weights`) and previous
                (`normalised_weights_old`) normalised importance weights.

        Returns:
            smc_state: SMC state with `recycling_constant` set to the CESS.
        """

        weights = smc_state.normalised_weights
        weights_old = smc_state.normalised_weights_old

        # Particles with zero previous weight also have zero current weight, so contribute 0.
        index = weights_old > 0
        ratios = np.divide(np.square(weights), weights_old, out=np.zeros_like(weights), where=index)
        denominator = self.executor.total(ratios)
        smc_state.recycling_constant = smc_state.num_particles / denominator

        return smc_state
