import warnings

import autograd.numpy as np
from scipy.optimize import bisect

from pysmc.tempering.base import TemperingBase


class AdaptiveTempering(TemperingBase):
    """Choose each temperature so that the ESS after reweighting is ``alpha`` times N.

    The ESS is computed over the particles on all processes, through the executor, and every
    process gets the same temperature.

    To predict the ESS at a candidate temperature without evaluating the target there, it
    assumes the target's log density is log prior + phi * log likelihood, linear in phi (see
    :class:`~pysmc.target.base.TargetBase`). On its first call it checks this on the current
    particles, with one extra evaluation at phi = 0.5, and warns if the target isn't linear in
    phi or doesn't depend on it. The sampler's weights don't rely on the assumption, so the
    estimates stay valid; only the ESS after each step will differ from ``alpha`` times N.
    """

    # Largest deviation from linearity in phi, relative to the size of the log densities, that
    # counts as linear.
    linearity_tolerance = 1e-6

    def __init__(self, alpha=0.5, executor=None):
        super().__init__(executor)
        self.alpha = alpha  # ESS threshold
        self._checked_linearity = False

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
        log_full = smc_state.target.logpdf(smc_state.positions, phi=1.0)
        log_likelihood = log_full - log_prior

        if not self._checked_linearity:
            self._checked_linearity = True
            self._check_linearity(smc_state, log_prior, log_full)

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

    def _check_linearity(self, smc_state, log_prior, log_full):
        """Warn if log pi_phi isn't linear in phi, or doesn't depend on phi, at these particles."""
        log_half = smc_state.target.logpdf(smc_state.positions, phi=0.5)
        finite = np.isfinite(log_prior) & np.isfinite(log_full) & np.isfinite(log_half)
        deviation, dependence = 0.0, 0.0
        if np.any(finite):
            lp0, lp1, lph = log_prior[finite], log_full[finite], log_half[finite]
            scale = 1.0 + np.abs(lp0) + np.abs(lp1)
            deviation = float(np.max(np.abs(lph - 0.5 * (lp0 + lp1)) / scale))
            dependence = float(np.max(np.abs(lp1 - lp0)))
        num_finite = self.executor.sum(np.sum(finite))
        deviation = self.executor.max(deviation)
        dependence = self.executor.max(dependence)
        if num_finite == 0 or self.executor.rank != 0:
            return
        if deviation > self.linearity_tolerance:
            warnings.warn(
                "AdaptiveTempering assumes the target's log density is log prior + phi * log "
                f"likelihood, but it isn't linear in phi (relative deviation {deviation:.2g} at "
                "phi = 0.5). The estimates are still valid, but the ESS after each step won't "
                "match alpha * N. See TargetBase for the expected form.",
                UserWarning,
                stacklevel=3,
            )
        elif dependence == 0.0:
            warnings.warn(
                "The target's log density doesn't change with phi at these particles, so there "
                "is nothing to temper; AdaptiveTempering will go straight to phi = 1. Does the "
                "target use phi?",
                UserWarning,
                stacklevel=3,
            )
