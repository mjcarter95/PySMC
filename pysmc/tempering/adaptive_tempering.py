import autograd.numpy as np
from scipy.optimize import bisect

from pysmc.tempering.base import TemperingBase


class AdaptiveTempering(TemperingBase):
    """Choose each temperature so that the ESS after reweighting is ``alpha`` times N.

    The ESS is computed over the particles on all processes, through the executor, and every
    process gets the same temperature.
    """

    def __init__(self, alpha=0.5, executor=None):
        super().__init__(executor)
        self.alpha = alpha  # ESS threshold

    def calculate_phi(self, smc_state):
        """
        Description
        -----------
        Calculate the new temperature by maximising the ESS
        of the current set of samples.

        Parameters
        ----------
        args: Arguments required for this tempering scheme
              (old_temperature, p_logpdf_x, alpha)

        Returns
        -------
        opt_lambda: value of lambda that maximises the ESS
        """

        p_logpdf_x_new_phi_old = smc_state.target.logpdf(smc_state.positions, phi=smc_state.phi)

        # Precalculate the log prior and likelihood for efficiency
        log_prior = smc_state.target.logpdf(smc_state.positions, phi=0.0)
        log_prior = np.where(np.isnan(log_prior), -np.inf, log_prior)
        log_likelihood = smc_state.target.logpdf(smc_state.positions, phi=1.0) - log_prior

        def _ess(new_phi):
            # Calculate logw at the new temperature
            logw = (new_phi * log_likelihood + log_prior) - p_logpdf_x_new_phi_old

            # Normalise the weights
            index = ~np.isneginf(logw)

            smc_log_likelihood = self.executor.logsumexp(logw[index])

            # Normalise the weights
            wn = np.exp(logw[index] - smc_log_likelihood)

            # Calculate the ESS
            # Sum locally, then over the processes
            ESS = 1 / self.executor.sum(np.sum(np.square(wn)))

            return ESS - smc_state.num_particles * self.alpha

        if _ess(1.0) >= 0:
            _phi = 1.0
        else:
            _phi = bisect(_ess, smc_state.phi, 1.0)

        # Every process runs the same bisection on the same reduced ESS values, so they agree
        # on phi. Take rank 0's value anyway, in case a reduction differs in the last bit
        # between processes, which MPI recommends against but does not forbid.
        _phi = self.executor.bcast(_phi)

        smc_state.phi_old = smc_state.phi
        smc_state.phi = _phi

        return smc_state
