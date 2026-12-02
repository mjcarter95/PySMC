import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor
from pysmc.recycling.none import NoRecycling
from pysmc.resampling.multinomial import MultinomialResampling


def normalise_weights(log_weights, executor=None):
    """Normalise log weights, over the particles on all processes.

    Only finite log weights count. A log weight of -inf, +inf or NaN (for example from a
    particle where the target couldn't be evaluated) is left out of the normalising constant
    and gets normalised weight 0, so it can't turn the other weights into NaN.

    Args:
        log_weights: Unnormalised log weights of this process's particles.
        executor: Executor the sampler runs on. Defaults to a single process.

    Returns:
        ``(normalised_weights, log_normalising_constant)``: the weights, which sum to 1 over all
        processes, and the log of the sum of the finite unnormalised weights.

    Raises:
        ValueError: If no particle on any process has a finite log weight.
    """

    if executor is None:
        executor = SequentialExecutor()

    finite = np.isfinite(log_weights)
    log_normalising_constant = executor.logsumexp(log_weights[finite])
    if not np.isfinite(log_normalising_constant):
        raise ValueError(
            "No particle has a finite log weight, so the weights can't be normalised. The "
            "target may be -inf, +inf or NaN at every particle."
        )
    normalised_weights = np.zeros(np.shape(log_weights))
    normalised_weights[finite] = np.exp(log_weights[finite] - log_normalising_constant)

    # log Z = max + log(sum exp(log_weights - max)) is rounded to about abs(log Z) * 1e-16, so
    # when the log weights are huge (e.g. after a divergent move) the weights above don't sum to
    # 1: by 1e15 they are off by a few percent, and from about 1e17, where log N is lost
    # entirely, N equal log weights each get weight 1. Then normalise relative to the largest log
    # weight instead, which always sums to 1. Only then, so that ordinary runs (where the sum is
    # 1 to rounding) are unchanged to the last bit.
    if abs(executor.sum(np.sum(normalised_weights)) - 1.0) > 1e-8:
        local_max = np.max(log_weights[finite]) if finite.any() else -np.inf
        shifted = np.zeros(np.shape(log_weights))
        shifted[finite] = np.exp(log_weights[finite] - executor.max(local_max))
        normalised_weights = shifted / executor.sum(np.sum(shifted))

    return normalised_weights, log_normalising_constant


def estimate_moments(smc_state, executor=None):
    """Importance-sampling estimates of the target's mean and variance.

    Particles with zero weight don't contribute. Their positions may be non-finite (for example
    after an HMC trajectory diverged), and 0 * inf would otherwise make the estimates NaN.

    Args:
        smc_state: State with the particle positions and normalised weights.
        executor: Executor the sampler runs on. Defaults to a single process.

    Returns:
        ``(mean, variance)`` of the (constrained) target, over the particles on all processes.
    """

    if executor is None:
        executor = SequentialExecutor()

    if hasattr(smc_state.target, "constrain"):
        x_constrained = smc_state.target.constrain(smc_state.positions)
    else:
        x_constrained = smc_state.positions.copy()

    weighted = (smc_state.normalised_weights > 0)[:, np.newaxis]
    x_constrained = np.where(weighted, x_constrained, 0.0)

    mean = executor.weighted_sum(x_constrained, smc_state.normalised_weights)
    var = executor.weighted_sum(
        np.where(weighted, np.square(x_constrained - mean), 0.0), smc_state.normalised_weights
    )

    return mean, var


def estimate_moments_tempered(
    smc_states, smc_statistics, recycling=None, executor=None, resampler=None
):
    r"""Estimate moments of the final target from every tempered iteration and recycle them.

    Implements the recycling scheme of [1] (Section IV-A, Eqs. 37-41). For each iteration t with
    tempered target \pi_t(x) \propto \pi(x)^{\phi_t}:

    1. Resample the particles according to the SMC weights W_t (Eqs. 37-38), so the resampled
       particles are (approximately) distributed according to \pi_t.
    2. Re-weight the resampled particles towards the final target with
       w_t(x) = \pi(x) / \pi(x, \phi_t) (Eq. 40) and form the self-normalised importance
       sampling estimates of the mean and variance (Eq. 39).
    3. Compute the recycling constant for iteration t from these weights; with
       :class:`~pysmc.recycling.ESSRecycling` this is the ESS of w_t, which gives the optimal
       combination coefficients \lambda_t of Eq. 46.

    The estimates from all iterations are then combined by the recycling scheme (Eq. 41).
    The states in ``smc_states`` are not modified.

    Args:
        smc_states: SMC states recorded at each iteration.
        smc_statistics: Statistics object with ``mean_estimate``, ``variance_estimate`` and
            ``recycling_constants`` arrays of length K.
        recycling: Recycling scheme. Defaults to :class:`~pysmc.recycling.NoRecycling`.
        executor: Executor. Defaults to :class:`~pysmc.executor.sequential.SequentialExecutor`.
        resampler: Resampling scheme used in step 1. Defaults to
            :class:`~pysmc.resampling.MultinomialResampling` with a fresh generator; pass the
            sampler's own resampler for reproducible results.

    [1] Nguyen, T. L. T., Septier, F., Peters, G. W. and Delignon, Y. (2016). Efficient
    sequential Monte-Carlo samplers for Bayesian inference. IEEE Transactions on Signal
    Processing, 64(5), 1305-1319.
    """

    if recycling is None:
        recycling = NoRecycling()
    if executor is None:
        executor = SequentialExecutor()
    if resampler is None:
        resampler = MultinomialResampling(executor=executor, rng=np.random.default_rng())

    for k, smc_state in enumerate(smc_states):
        # Resample from the SMC weights W_t. ``copy`` copies every array, so the recorded
        # state is left untouched.
        state, _ = resampler.resample(smc_state.copy())

        # Re-weight the resampled particles from pi_t to the final target pi. After resampling
        # every log weight is log Z_hat_t - log N, so adding log pi(x) - log pi_t(x) gives log
        # weights that sum (on the natural scale) to an estimate of the final target's
        # normalising constant, which the NC recycling constant uses.
        state.logw = state.target.logpdf(state.positions) - state.target.logpdf(
            state.positions, phi=state.phi
        )
        # ``update_weights`` keeps the uniform weights left by resampling as the previous weights,
        # which the CESS recycling constant needs (the recorded state's are for other particles).
        log_weights = state.log_weights + state.logw
        normalised_weights, log_normalising_constant = normalise_weights(
            log_weights, executor=executor
        )
        state.update_weights(log_weights, log_normalising_constant, normalised_weights)

        # Calculate mean and variance estimates, as well as recycling coefficients
        smc_statistics.mean_estimate[k], smc_statistics.variance_estimate[k] = estimate_moments(
            state, executor=executor
        )
        smc_statistics.recycling_constants[k] = recycling.calculate_constant(
            state
        ).recycling_constant

    # Recycle mean and variance estimates using recycling coefficients
    smc_statistics = recycling.recycle_mean(smc_statistics)
    smc_statistics = recycling.recycle_variance(smc_statistics)

    return smc_states, smc_statistics
