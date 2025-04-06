import autograd.numpy as np
from scipy.optimize import bisect
from scipy.special import logsumexp

from pysmc.tempering.base import TemperingBase

class AdaptiveTempering(TemperingBase):
    def __init__(self, alpha=0.5):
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

        x_new, p_logpdf_x_new_phi_old, old_phi = smc_state.positions, smc_state.log_pdfs, smc_state.phi

        # Precalculate the log prior and likelihood for efficiency
        log_prior = smc_state.target.logpdf(x_new, phi=0.0)
        log_prior = np.where(np.isnan(log_prior), -np.inf, log_prior)
        log_likelihood = smc_state.target.logpdf(x_new, phi=1.0) - log_prior

        def _ess(new_phi):
            # Calculate logw at the new temperature
            logw = (new_phi * log_likelihood + log_prior) - p_logpdf_x_new_phi_old

            # Normalise the weights
            index = ~np.isneginf(logw)

            smc_log_likelihood = logsumexp(logw[index])

            # Normalise the weights
            wn = np.exp(logw[index] - smc_log_likelihood)

            # Calculate the ESS
            ESS = 1 / np.sum(np.square(wn))

            return ESS - smc_state.num_particles * self.alpha 

        if _ess(1.0) >= 0:
            _phi = 1.0
        else:
                _phi = bisect(_ess, old_phi, 1.0)

        smc_state.phi_old = smc_state.phi
        smc_state.phi = _phi

        return smc_state
