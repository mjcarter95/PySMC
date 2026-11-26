import autograd.numpy as np
from scipy.stats import multivariate_normal


def draw_rows(distribution, num, dim, rng=None):
    """Draw ``num`` samples of a ``dim``-dimensional distribution as a ``(num, dim)`` array.

    SciPy's frozen multivariate distributions return shape ``(num,)`` when ``dim == 1`` and
    ``(dim,)`` when ``num == 1``; this always returns one row per sample. With ``rng=None`` the
    distribution draws from its own generator (its ``seed``).
    """
    kwargs = {} if rng is None else {"random_state": rng}
    return np.reshape(distribution.rvs(num, **kwargs), (num, dim))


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


def check_jitter(jitter, name):
    """Validate a jitter fraction: a number in [0, 1)."""
    if isinstance(jitter, bool) or not np.isscalar(jitter) or not 0 <= jitter < 1:
        raise ValueError(f"{name} must be a number in [0, 1), got {jitter!r}.")
    return float(jitter)


def jitter_step_size(step_size, jitter, rng):
    """Step sizes ``step_size * U(1 - jitter, 1 + jitter)``, one draw per entry.

    Draws nothing from ``rng`` and returns ``step_size`` unchanged when ``jitter`` is 0.
    """
    if jitter == 0:
        return step_size
    return step_size * rng.uniform(1 - jitter, 1 + jitter, size=np.shape(step_size))


def gaussian_momentum(inv_metric):
    """Momentum distribution N(0, M) for the diagonal inverse metric M^-1 = ``inv_metric``."""
    inv_metric = np.asarray(inv_metric, dtype=float)
    return multivariate_normal(mean=np.zeros(inv_metric.size), cov=np.diag(1 / inv_metric))


def rw_accept_reject(smc_state, log_q_forward, log_q_reverse, rng=None):
    """Metropolis-Hastings accept/reject for a move x -> x'.

    x is ``positions_old`` and x' is ``positions``.

    The log acceptance ratio is

        log pi_phi(x') - log pi_phi(x) + log q(x | x') - log q(x' | x),

    with both target terms at the current temperature, so the kernel is invariant for pi_phi.

    Args:
        smc_state: State after the proposal, holding x in ``positions_old`` and x' in
            ``positions``.
        log_q_forward: log q(x' | x), the density of the move that was made.
        log_q_reverse: log q(x | x'), the density of the reverse move.
        rng: Random number generator.

    Returns:
        Boolean array, True where the move is accepted.
    """
    if rng is None:
        rng = np.random.default_rng()
    log_acceptance_ratio = (
        smc_state.target.logpdf(smc_state.positions, phi=smc_state.phi)
        - smc_state.target.logpdf(smc_state.positions_old, phi=smc_state.phi)
        + log_q_reverse
        - log_q_forward
    )

    # Accept or reject the proposed samples
    accepted = np.log(rng.uniform(size=smc_state.num_particles_local)) < log_acceptance_ratio

    return accepted


def hmc_accept_reject(smc_state, inv_metric=None, rng=None):
    """Metropolis accept/reject for an HMC trajectory (x, r) -> (x', r').

    x and r are ``positions_old`` and ``momenta_old``; x' and r' are ``positions`` and
    ``momenta``. The log acceptance ratio is the change in log pi_phi(x) - (1/2) r^T M^-1 r, with
    the same M^-1 as the dynamics and the momentum distribution N(0, M).

    Args:
        smc_state: State after the trajectory.
        inv_metric: Diagonal of M^-1, one value per dimension. Defaults to the identity.
        rng: Random number generator.

    Returns:
        Boolean array, True where the move is accepted.
    """
    if rng is None:
        rng = np.random.default_rng()
    if inv_metric is None:
        inv_metric = np.ones(smc_state.target.dim)

    def kinetic_energy(r):
        return 0.5 * np.einsum("ij,j,ij->i", r, inv_metric, r)

    # Calculate the Hamiltonian at both ends, at the current temperature
    H1 = smc_state.target.logpdf(smc_state.positions, phi=smc_state.phi) - kinetic_energy(
        smc_state.momenta
    )
    H0 = smc_state.target.logpdf(smc_state.positions_old, phi=smc_state.phi) - kinetic_energy(
        smc_state.momenta_old
    )

    # Calculate the acceptanace rate and probability
    acceptance_ratio = np.exp(H1 - H0)
    acceptance_probability = np.minimum(1.0, acceptance_ratio)

    # Accept or reject the proposed samples
    accepted = rng.uniform(size=smc_state.num_particles_local) < acceptance_probability

    return accepted
