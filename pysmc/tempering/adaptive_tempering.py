import warnings

import autograd.numpy as np
from scipy.optimize import bisect, brentq

from pysmc.tempering.base import TemperingBase


def incremental_ess(log_likelihood, delta_phi, executor):
    """ESS of the incremental weights exp(delta_phi * log likelihood), over all processes.

    Under the linear form log pi_phi = log prior + phi * log likelihood, these are the weights
    from pi_phi_old to pi_(phi_old + delta_phi). They are exact whatever the size of the log
    likelihoods: at ``delta_phi = 0`` every weight is 1, and the ESS is the number of particles.

    Args:
        log_likelihood: Finite log likelihoods of this process's particles.
        delta_phi: Temperature increment, at least 0.
        executor: Executor the sampler runs on.

    Returns:
        The effective sample size, between 1 and the number of particles over all processes.
    """
    logw = delta_phi * log_likelihood
    index = ~np.isneginf(logw)
    log_total = executor.logsumexp(logw[index])
    wn = np.exp(logw[index] - log_total)
    # Sum locally, then over the processes
    return 1 / executor.sum(np.sum(np.square(wn)))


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

    The ESS can only fall as phi rises: its log has derivative 2 (E_w[l] - E_w2[l]) <= 0 in
    phi, where l is the log likelihood and E_w, E_w2 are means weighted by w and w^2. So the
    bracket (phi_old, 1] holds exactly one root, and any bracketing solver finds it.

    Args:
        alpha: Target ESS, as a fraction of the number of particles.
        executor: Executor the sampler runs on. Defaults to a single process.
        solver: Root finder for the next temperature. ``"bisect"`` (the default) bisects
            ESS - alpha * N, about 41 ESS evaluations per temperature. ``"brentq"`` runs
            Brent's method on log ESS - log(alpha * N), about 10. Each evaluation is two
            reductions over the processes, so ``"brentq"`` mostly helps under MPI. The two
            agree on phi to about 1e-12, so seeded runs aren't bitwise identical between them.
    """

    #: Values of the ``solver`` argument.
    SOLVERS = ("bisect", "brentq")

    # Largest deviation from linearity in phi, relative to the size of the log densities, that
    # counts as linear.
    linearity_tolerance = 1e-6

    def __init__(self, alpha=0.5, executor=None, solver="bisect"):
        super().__init__(executor)
        if solver not in self.SOLVERS:
            raise ValueError(
                f"Invalid solver {solver!r}; available: {', '.join(map(repr, self.SOLVERS))}."
            )
        self.alpha = alpha  # ESS threshold
        self.solver = solver
        self._checked_linearity = False

    def calculate_phi(self, smc_state):
        """Set ``phi_old`` to the current temperature and ``phi`` to the next one.

        The next temperature is the phi in (phi_old, 1] at which the ESS of the incremental
        weights is ``alpha`` times N, found by bisection, or 1 if the ESS at phi = 1 is already
        at least that.

        Under the linear form, the incremental log weight of each particle is
        (phi - phi_old) * log likelihood. Computing it this way, rather than as the difference
        of the log densities at phi and phi_old, keeps it exact for particles with huge log
        densities: subtracting two values of order 1e100 or more leaves no correct digits. A
        particle whose log likelihood isn't finite gets zero weight.

        Raises:
            ValueError: If no more than ``alpha`` times N particles, over all processes, have a
                finite log likelihood, so the ESS can't reach its target at any temperature.
        """
        phi_old = smc_state.phi
        if phi_old >= 1.0:
            # Already at the target: the remaining iterations stay there.
            smc_state.phi_old = smc_state.phi = 1.0
            return smc_state

        # Precalculate the log prior and likelihood for efficiency
        log_prior = smc_state.target.logpdf(smc_state.positions, phi=0.0)
        log_prior = np.where(np.isnan(log_prior), -np.inf, log_prior)
        log_full = smc_state.target.logpdf(smc_state.positions, phi=1.0)
        with np.errstate(invalid="ignore"):
            log_likelihood = log_full - log_prior

        if not self._checked_linearity:
            self._checked_linearity = True
            self._check_linearity(smc_state, log_prior, log_full)

        # Particles with a non-finite log likelihood get zero incremental weight. At phi_old
        # every other weight is 1, so the ESS there is the number of usable particles, and the
        # bisection needs it to be above alpha * N.
        usable = np.isfinite(log_likelihood)
        num_usable = self.executor.sum(np.sum(usable))
        if num_usable <= self.alpha * smc_state.num_particles:
            raise ValueError(
                f"AdaptiveTempering can't choose the next temperature: only {int(num_usable)} of "
                f"{smc_state.num_particles} particles have a finite log likelihood (log pi at "
                f"phi = 1 minus log pi at phi = 0), so the ESS can't reach alpha * N = "
                f"{self.alpha * smc_state.num_particles:g}."
            )
        log_likelihood = log_likelihood[usable]

        target_ess = smc_state.num_particles * self.alpha

        def _ess(new_phi):
            return incremental_ess(log_likelihood, new_phi - phi_old, self.executor) - target_ess

        def _log_ess(new_phi):
            ess = incremental_ess(log_likelihood, new_phi - phi_old, self.executor)
            return np.log(ess) - np.log(target_ess)

        if _ess(1.0) >= 0:
            _phi = 1.0
        elif self.solver == "brentq":
            _phi = brentq(_log_ess, phi_old, 1.0)
        else:
            _phi = bisect(_ess, phi_old, 1.0)

        # Every process runs the same root finder on the same reduced ESS values, so they agree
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
