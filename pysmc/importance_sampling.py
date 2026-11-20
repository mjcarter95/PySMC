import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor
from pysmc.recycling.none import NoRecycling
from pysmc.resampling.multinomial import MultinomialResampling


def normalise_weights(log_weights, executor=None):
    """
    Description:
        Normalise the log weights to avoid numerical underflow.

    Args:
        log_weights: Unnormalised log weights.

    Returns:
        normalised_log_weights: Normalised log weights.
    """

    if executor is None:
        executor = SequentialExecutor()

    indices = np.isfinite(log_weights)
    log_normalising_constant = executor.logsumexp(log_weights[indices])
    normalised_weights = np.exp(log_weights - log_normalising_constant)

    return normalised_weights, log_normalising_constant


def estimate_moments(smc_state, executor=None):
    """
    Description:
        Importance sampling estimate of the mean and variance of the
        target distribution.

    Args:
        x: Particle positions.
        wn: Normalised importance weights.

    Returns:
        mean_estimate: Estimated mean of the target distribution.
        variance_estimate: Estimated variance of the target distribution.
    """

    if executor is None:
        executor = SequentialExecutor()

    if hasattr(smc_state.target, "constrain"):
        x_constrained = smc_state.target.constrain(smc_state.positions)
    else:
        x_constrained = smc_state.positions.copy()

    mean = executor.weighted_sum(x_constrained, smc_state.normalised_weights)
    var = executor.weighted_sum(np.square(x_constrained - mean), smc_state.normalised_weights)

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
        state.log_weights = state.log_weights + state.logw
        state.normalised_weights, state.log_normalising_constant = normalise_weights(
            state.log_weights, executor=executor
        )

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
