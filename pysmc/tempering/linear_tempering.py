import numpy as np

from pysmc.tempering.base import TemperingBase


class LinearTempering(TemperingBase):
    def calculate_phi(self, smc_state):
        """
        Description
        -----------
        Calculate the new temperature through a linear schedule

        Parameters
        ----------
        args: Arguments required for this tempering scheme
              (k, K)

        Returns
        -------
        lambda: value of the linear schedule at iteration K
        """

        k, K = smc_state.k, smc_state.num_iters

        if k == 0:
            _phi = 1 / K
        else:
            increment = (1 - 1 / K) / (K - 1)

            _phi = 1 / K + increment * k

        _phi = np.clip(_phi, 0, 1)

        smc_state.phi_old = smc_state.phi
        smc_state.phi = _phi
        return smc_state
