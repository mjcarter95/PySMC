import warnings

import autograd.numpy as np
from scipy.optimize import bisect, brentq

from pysmc.tempering.base import TemperingBase


def incremental_ess(log_likelihood, delta_phi, executor, log_weights=None, num_particles=None):
    """ESS of the incremental weights exp(delta_phi * log likelihood), over all processes.

    Under the linear form log pi_phi = log prior + phi * log likelihood, these are the weights
    from pi_phi_old to pi_(phi_old + delta_phi). They are exact whatever the size of the log
    likelihoods: at ``delta_phi = 0`` every weight is 1, and the ESS is the number of particles.

    With ``log_weights``, the particles' current normalised log weights log W_i, it is instead
    the conditional ESS of Zhou, Johansen & Aston (2016), N (sum W_i w_i)^2 / sum W_i w_i^2 with
    w_i the incremental weights: how much the step alone degrades the particle approximation,
    whatever the weights it starts from. It equals the ESS of the incremental weights when the
    W_i are all 1/N, and N times the weight the particles passed carry at ``delta_phi = 0``.

    Args:
        log_likelihood: Finite log likelihoods of this process's particles.
        delta_phi: Temperature increment, at least 0.
        executor: Executor the sampler runs on.
        log_weights: Normalised log weights of the same particles (over all processes, the
            weights of every particle, these and any left out, sum to 1), or None for equal
            weights.
        num_particles: Number of particles over all processes, needed with ``log_weights``.

    Returns:
        The effective sample size, at most the number of particles over all processes.
    """
    logw = delta_phi * log_likelihood
    if log_weights is not None:
        # log N + 2 log sum W w - log sum W w^2, each sum a log-sum-exp over all processes
        log_ess = (
            np.log(num_particles)
            + 2 * executor.logsumexp(log_weights + logw)
            - executor.logsumexp(log_weights + 2 * logw)
        )
        return np.exp(log_ess)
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

    **Measure** (``measure``). ``"ess"`` (the default) sets the ESS of the incremental weights
    to ``alpha`` times N, treating the current weights as equal. ``"cess"`` sets the conditional
    ESS (Zhou, Johansen & Aston, 2016; see :func:`incremental_ess`), which accounts for the
    current weights. The two agree whenever the particles have just been resampled, when the
    weights are equal. They differ after a step that did not resample: the ESS lets the step cut
    the ESS by about a factor ``alpha`` whatever it already is, while the conditional ESS
    measures how much the step alone degrades the current weights. Without resampling
    (``resampling_threshold=0``) the conditional ESS lets the temperature run away: once the
    weights are degenerate, further steps look cheap, and phi reaches 1 in a few steps. Use
    ``"cess"`` only with resampling.

    Either measure can only fall as phi rises: its log has derivative 2 (E_Ww[l] - E_Ww2[l]) <= 0
    in phi, where l is the log likelihood and E_Ww, E_Ww2 are means weighted by W w and W w^2
    (W = 1/N for the ESS). So the bracket (phi_old, 1] holds exactly one root, and any
    bracketing solver finds it.

    Args:
        alpha: Target ESS, as a fraction of the number of particles.
        executor: Executor the sampler runs on. Defaults to a single process.
        solver: Root finder for the next temperature. ``"bisect"`` (the default) bisects
            ESS - alpha * N, about 41 ESS evaluations per temperature. ``"brentq"`` runs
            Brent's method on log ESS - log(alpha * N), about 10. Each evaluation is two
            reductions over the processes, so ``"brentq"`` mostly helps under MPI. The two
            agree on phi to about 1e-12, so seeded runs aren't bitwise identical between them.
        measure: ``"ess"`` (the default) or ``"cess"``: the ESS of the incremental weights, or
            the conditional ESS, which accounts for the current weights (see above).
    """

    #: Values of the ``solver`` argument.
    SOLVERS = ("bisect", "brentq")

    #: Values of the ``measure`` argument.
    MEASURES = ("ess", "cess")

    # Largest deviation from linearity in phi, relative to the size of the log densities, that
    # counts as linear.
    linearity_tolerance = 1e-6

    def __init__(self, alpha=0.5, executor=None, solver="bisect", measure="ess"):
        super().__init__(executor)
        if solver not in self.SOLVERS:
            raise ValueError(
                f"Invalid solver {solver!r}; available: {', '.join(map(repr, self.SOLVERS))}."
            )
        if measure not in self.MEASURES:
            raise ValueError(
                f"Invalid measure {measure!r}; available: {', '.join(map(repr, self.MEASURES))}."
            )
        self.alpha = alpha  # ESS threshold
        self.solver = solver
        self.measure = measure
        self._checked_linearity = False

    def calculate_phi(self, smc_state):
        """Set ``phi_old`` to the current temperature and ``phi`` to the next one.

        The next temperature is the phi in (phi_old, 1] at which the ``measure`` (ESS or
        conditional ESS) of the incremental weights is ``alpha`` times N, found by bisection,
        or 1 if it is already at least that at phi = 1.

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
        # every other incremental weight is 1, so the ESS there is N times the weight the
        # usable particles carry (their number, with equal weights), and the bisection needs it
        # to be above alpha * N.
        usable = np.isfinite(log_likelihood)
        num_usable = self.executor.sum(np.sum(usable))
        log_weights = self._current_log_weights(smc_state) if self.measure == "cess" else None
        if log_weights is None:
            usable_fraction = num_usable / smc_state.num_particles
        else:
            log_weights = log_weights[usable]
            usable_fraction = np.exp(self.executor.logsumexp(log_weights))
        if usable_fraction <= self.alpha:
            raise ValueError(
                f"AdaptiveTempering can't choose the next temperature: only {int(num_usable)} of "
                f"{smc_state.num_particles} particles have a finite log likelihood (log pi at "
                f"phi = 1 minus log pi at phi = 0), carrying {usable_fraction:.3g} of the "
                f"weight, so the ESS can't reach alpha * N = "
                f"{self.alpha * smc_state.num_particles:g}."
            )
        log_likelihood = log_likelihood[usable]

        target_ess = smc_state.num_particles * self.alpha

        def ess_at(new_phi):
            return incremental_ess(
                log_likelihood,
                new_phi - phi_old,
                self.executor,
                log_weights=log_weights,
                num_particles=smc_state.num_particles,
            )

        def _ess(new_phi):
            return ess_at(new_phi) - target_ess

        def _log_ess(new_phi):
            return np.log(ess_at(new_phi)) - np.log(target_ess)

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

    def _current_log_weights(self, smc_state):
        """This process's normalised log weights, or None if every weight is 1/N.

        With equal weights the conditional ESS is the ESS of the incremental weights, computed
        as before, so runs that resample at every temperature choose the same temperatures.
        """
        log_weights = np.asarray(smc_state.log_weights, dtype=float)
        empty = log_weights.size == 0
        high = self.executor.max(-np.inf if empty else np.max(log_weights))
        low = -self.executor.max(-np.inf if empty else -np.min(log_weights))
        if low == high:
            return None
        return log_weights - smc_state.log_normalising_constant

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
