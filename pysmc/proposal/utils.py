import autograd.numpy as np

from pysmc.random import Site


def draw_rows(distribution, draws, site, dim):
    """One draw of ``distribution`` per particle of ``draws``, as a ``(len(draws), dim)`` array.

    Particle i's draw comes from its own keyed stream at ``site``. A distribution with
    ``from_normal(z)``, which maps standard normals of shape (N, dim) to draws (as
    :class:`DiagonalGaussian` does), is drawn vectorised. Any other is drawn by its
    ``rvs(1, random_state)``, from a NumPy generator keyed by the event, site and particle: a
    Python loop over the particles.
    """
    if callable(getattr(distribution, "from_normal", None)):
        z = draws.normal(site, size=(dim,))
        return np.reshape(distribution.from_normal(z), (len(draws), dim))
    rows = [
        np.reshape(distribution.rvs(1, random_state=draws.rand.generator(site, draws.k, i)), (dim,))
        for i in draws.ids
    ]
    return np.reshape(np.array(rows, dtype=float), (len(draws), dim))


def logpdf_and_grad(target, x, phi=1.0):
    """Log densities and gradients of ``target`` at a batch ``x``, as ``(N,)`` and ``(N, dim)``.

    Uses the target's ``logpdf_and_grad`` if it has one (one evaluation for both), and its
    ``logpdf`` and ``logpdfgrad`` otherwise. Some targets (e.g. SciPy frozen distributions)
    return a scalar log density for a single row, so the results are reshaped.
    """
    combined = getattr(target, "logpdf_and_grad", None)
    if callable(combined):
        log_pdfs, grads = combined(x, phi=phi)
    else:
        log_pdfs, grads = target.logpdf(x, phi=phi), target.logpdfgrad(x, phi=phi)
    return np.reshape(log_pdfs, (len(x),)), np.reshape(grads, np.shape(x))


def check_inv_metric(inv_metric, dim):
    """Validate a diagonal inverse metric M^-1 and return it as a float array.

    Args:
        inv_metric: Diagonal of M^-1, one value per dimension.
        dim: Dimension of the target.

    Returns:
        The inverse metric as a float array of shape ``(dim,)``.

    Raises:
        ValueError: If it has the wrong shape or a non-positive or non-finite entry.
    """
    inv_metric = np.asarray(inv_metric, dtype=float)
    if inv_metric.shape != (dim,):
        raise ValueError(
            f"inv_metric must be the diagonal of M^-1 with shape ({dim},), got {inv_metric.shape}."
        )
    if not np.all(np.isfinite(inv_metric) & (inv_metric > 0)):
        raise ValueError("inv_metric entries must be positive and finite.")
    return inv_metric


def check_positive(value, name):
    """Validate a step size or scale: a positive finite scalar, or a 1-D array of them.

    Returns:
        A float for a scalar, or a copy of the array.

    Raises:
        ValueError: Naming ``name``, if the value is invalid.
    """
    values = np.asarray(value, dtype=float)
    if values.ndim > 1 or values.size == 0 or not np.all(np.isfinite(values) & (values > 0)):
        raise ValueError(
            f"{name} must be a positive finite scalar or a 1-D array of them, one per "
            f"particle, got {value!r}."
        )
    return float(values) if values.ndim == 0 else values.copy()


def check_divergence_threshold(threshold):
    """Validate a divergence threshold: a positive number (``inf`` turns the check off)."""
    try:
        value = float(threshold)
    except (TypeError, ValueError):
        value = np.nan
    if not value > 0:
        raise ValueError(f"divergence_threshold must be a positive number, got {threshold!r}.")
    return value


def count_divergent(forward_kernel, executor):
    """Number of divergent moves in the kernel's latest move, over all processes.

    Read from the proposal's ``last_divergent``; 0 for a proposal that doesn't record it.
    """
    divergent = getattr(forward_kernel, "last_divergent", None)
    if divergent is None:
        return 0
    return int(executor.sum(np.sum(divergent)))


def per_particle(value, num, name):
    """Broadcast a scalar to ``num`` particles, or check that an array has one value each."""
    values = np.asarray(value)
    if values.ndim == 1 and values.shape != (num,):
        raise ValueError(
            f"{name} has {values.size} values, but there are {num} particles on this process."
        )
    return np.broadcast_to(values, (num,))


def check_jitter(jitter, name):
    """Validate a jitter fraction: a number in [0, 1)."""
    if isinstance(jitter, bool) or not np.isscalar(jitter) or not 0 <= jitter < 1:
        raise ValueError(f"{name} must be a number in [0, 1), got {jitter!r}.")
    return float(jitter)


def jitter_step_size(step_size, jitter, draws):
    """Step sizes ``step_size * U(1 - jitter, 1 + jitter)``, one per particle of ``draws``.

    Returns ``step_size`` unchanged when ``jitter`` is 0.
    """
    if jitter == 0:
        return step_size
    u = draws.uniform(Site.STEP_JITTER)
    return step_size * (1 - jitter + 2 * jitter * u)


class DiagonalGaussian:
    """Zero-mean Gaussian with a diagonal covariance: the HMC/NUTS momenta and the RW steps.

    Draws are ``z * sqrt(variance)`` with z standard normal, and the log density is evaluated
    elementwise, so both cost O(dim) per draw, with no matrix factorisation. (SciPy's
    ``multivariate_normal`` with a dense covariance factorises it with an SVD on every draw.)

    Args:
        variance: Variance of each component, one positive value per dimension.
        precision: Its reciprocal, if known exactly (e.g. the inverse metric M^-1, for the
            momenta N(0, M)). Defaults to ``1 / variance``.

    Attributes:
        variance: Variance of each component.
        precision: Reciprocal of the variance of each component.
        dim: Dimension.
    """

    def __init__(self, variance, precision=None):
        self.variance = np.asarray(variance, dtype=float)
        self.precision = 1 / self.variance if precision is None else np.asarray(precision, float)
        self.dim = self.variance.size
        self._scale = np.sqrt(self.variance)
        self._log_norm = -0.5 * (self.dim * np.log(2 * np.pi) - np.sum(np.log(self.precision)))

    @classmethod
    def from_precision(cls, precision):
        """The Gaussian with the given precision (reciprocal variance) of each component."""
        precision = np.asarray(precision, dtype=float)
        return cls(1 / precision, precision=precision)

    def rvs(self, size=1, random_state=None):
        """Draw ``size`` samples, as an array of shape (size, dim).

        Args:
            size: Number of draws.
            random_state: NumPy Generator, or a seed for one. Defaults to fresh OS entropy.
        """
        if not isinstance(random_state, np.random.Generator):
            random_state = np.random.default_rng(random_state)
        return self.from_normal(random_state.standard_normal((size, self.dim)))

    def from_normal(self, z):
        """The draws ``z * sqrt(variance)`` given standard normal ``z`` of shape (..., dim)."""
        return z * self._scale

    def logpdf(self, x):
        """Log density at ``x``: shape (dim,) gives a scalar, (N, dim) gives (N,)."""
        x = np.asarray(x, dtype=float)
        return self._log_norm - 0.5 * np.sum(x * x * self.precision, axis=-1)


def gaussian_momentum(inv_metric):
    """Momentum distribution N(0, M) for the diagonal inverse metric M^-1 = ``inv_metric``."""
    return DiagonalGaussian.from_precision(inv_metric)


def rw_log_acceptance_ratio(smc_state, log_q_forward, log_q_reverse):
    """Metropolis-Hastings log acceptance ratio of a move x -> x' (see :func:`rw_accept_reject`).

    log pi_phi(x') - log pi_phi(x) + log q(x | x') - log q(x' | x), from the state's stored log
    densities at ``positions`` (x') and ``positions_old`` (x).
    """
    return smc_state.log_pdfs - smc_state.log_pdfs_old + log_q_reverse - log_q_forward


def hmc_log_acceptance_ratio(smc_state, inv_metric=None):
    """Log acceptance ratio of an HMC trajectory (x, r) -> (x', r') (see :func:`hmc_accept_reject`).

    The change in log pi_phi(x) - (1/2) r^T M^-1 r, that is H(x, r) - H(x', r') with H the
    Hamiltonian, from the state's stored log densities and momenta.
    """
    if inv_metric is None:
        inv_metric = np.ones(smc_state.target.dim)

    def kinetic_energy(r):
        return 0.5 * np.einsum("ij,j,ij->i", r, inv_metric, r)

    # The (negative) Hamiltonian at both ends, at the current temperature. The end of a
    # divergent trajectory is not finite, which gives a NaN or infinite ratio: silenced here,
    # and handled by the accept/reject step (probability 0) or the weights (weight 0).
    with np.errstate(over="ignore", invalid="ignore"):
        H1 = smc_state.log_pdfs - kinetic_energy(smc_state.momenta)
        H0 = smc_state.log_pdfs_old - kinetic_energy(smc_state.momenta_old)
        return H1 - H0


def rw_accept_reject(smc_state, log_q_forward, log_q_reverse, draws, return_probability=False):
    """Metropolis-Hastings accept/reject for a move x -> x'.

    x is ``positions_old`` and x' is ``positions``.

    The log acceptance ratio is

        log pi_phi(x') - log pi_phi(x) + log q(x | x') - log q(x' | x),

    with both target terms at the current temperature, so the kernel is invariant for pi_phi.
    The target terms are the state's stored ``log_pdfs`` and ``log_pdfs_old``, which must both
    be at ``smc_state.phi``: ``update_samples`` keeps the start's value as the old one, and the
    samplers keep the stored log densities at the temperature of the move.

    Args:
        smc_state: State after the proposal, holding x in ``positions_old`` and x' in
            ``positions``, and log pi_phi at them in ``log_pdfs_old`` and ``log_pdfs``.
        log_q_forward: log q(x' | x), the density of the move that was made.
        log_q_reverse: log q(x | x'), the density of the reverse move.
        draws: The move's :class:`~pysmc.random.Draws`, for the accept/reject uniforms.
        return_probability: Whether to also return the acceptance probabilities.

    Returns:
        Boolean array, True where the move is accepted; with ``return_probability``, the tuple
        ``(accepted, probability)``, with probability min(1, exp(log acceptance ratio)).
    """
    log_acceptance_ratio = rw_log_acceptance_ratio(smc_state, log_q_forward, log_q_reverse)

    # Accept or reject the proposed samples
    accepted = np.log(draws.uniform(Site.ACCEPT)) < log_acceptance_ratio

    if return_probability:
        with np.errstate(over="ignore"):
            probability = np.minimum(1.0, np.exp(log_acceptance_ratio))
        return accepted, np.where(np.isnan(probability), 0.0, probability)
    return accepted


def hmc_accept_reject(smc_state, draws, inv_metric=None, return_probability=False):
    """Metropolis accept/reject for an HMC trajectory (x, r) -> (x', r').

    x and r are ``positions_old`` and ``momenta_old``; x' and r' are ``positions`` and
    ``momenta``. The log acceptance ratio is the change in log pi_phi(x) - (1/2) r^T M^-1 r, with
    the same M^-1 as the dynamics and the momentum distribution N(0, M). The log densities are
    the state's stored ``log_pdfs`` and ``log_pdfs_old``, which must both be at
    ``smc_state.phi`` (see :func:`rw_accept_reject`).

    Args:
        smc_state: State after the trajectory, with log pi_phi at x and x' in ``log_pdfs_old``
            and ``log_pdfs``.
        inv_metric: Diagonal of M^-1, one value per dimension. Defaults to the identity.
        draws: The move's :class:`~pysmc.random.Draws`, for the accept/reject uniforms.
        return_probability: Whether to also return the acceptance probabilities.

    Returns:
        Boolean array, True where the move is accepted; with ``return_probability``, the tuple
        ``(accepted, probability)``, with probability min(1, exp(H1 - H0)).
    """
    # Calculate the acceptance ratio and probability, at the current temperature
    with np.errstate(over="ignore"):
        acceptance_ratio = np.exp(hmc_log_acceptance_ratio(smc_state, inv_metric))
    acceptance_probability = np.minimum(1.0, acceptance_ratio)

    # Accept or reject the proposed samples
    accepted = draws.uniform(Site.ACCEPT) < acceptance_probability

    if return_probability:
        return accepted, np.where(np.isnan(acceptance_probability), 0.0, acceptance_probability)
    return accepted
