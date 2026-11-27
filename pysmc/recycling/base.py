import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor


class RecyclingBase:
    """Base class for recycling schemes.

    A recycling scheme combines the estimates from every iteration up to k into one estimate,
    weighting iteration i by a coefficient lambda_i that is computed from the per-iteration
    ``recycling_constants`` c_i:

    - with linear constants (``log_constants = False``, e.g. ESS and CESS),
      lambda_i = c_i / sum_j c_j;
    - with log constants (``log_constants = True``, e.g. NC and BNC, whose constants are log
      normalising-constant estimates), lambda_i = exp(c_i) / sum_j exp(c_j), computed stably.

    Iterations whose constant is not finite get zero weight. With an ``iteration_selection``,
    the iterations it leaves out of the first k + 1 also get zero weight in the estimate at k
    (see :class:`~pysmc.recycling.selection.ChangePointSelection`). If no iteration up to k has
    positive weight, the recycled estimate at k is the estimate from iteration k alone.

    Args:
        executor: Executor to run on. Defaults to a single process.
        iteration_selection: Callable mapping the constants of iterations 0..k to a boolean
            mask of the iterations to recycle, or None to recycle them all.
    """

    log_constants = False

    def __init__(self, executor=None, iteration_selection=None):
        if executor is None:
            executor = SequentialExecutor()
        self.executor = executor
        self.iteration_selection = iteration_selection

    def calculate_constant(self, smc_state):
        """Set ``smc_state.recycling_constant`` for the current iteration."""

        return smc_state

    def combination_weights(self, constants):
        """Recycling coefficients lambda_i for the iterations with the given constants."""
        constants = np.asarray(constants, dtype=float)
        finite = np.isfinite(constants)
        if self.iteration_selection is not None:
            finite &= np.asarray(self.iteration_selection(constants), dtype=bool)
        weights = np.zeros_like(constants)
        if self.log_constants:
            if finite.any():
                weights[finite] = np.exp(constants[finite] - np.max(constants[finite]))
        else:
            weights[finite] = np.maximum(constants[finite], 0.0)

        total = np.sum(weights)
        if total <= 0:
            weights = np.zeros_like(constants)
            weights[-1] = 1.0
            return weights
        return weights / total

    def recycle_mean(self, smc_statistics):
        """Set ``recycled_mean_estimate[k] = sum_i lambda_i mean_estimate[i]`` over i <= k."""

        recycled_estimates = np.zeros([smc_statistics.K, smc_statistics.dim])
        for k in range(smc_statistics.K):
            weights = self.combination_weights(smc_statistics.recycling_constants[: k + 1])
            recycled_estimates[k] = weights @ smc_statistics.mean_estimate[: k + 1, :]

        smc_statistics.recycled_mean_estimate = recycled_estimates

        return smc_statistics

    def recycle_variance(self, smc_statistics):
        """Set the recycled variance: the variance of the lambda-weighted mixture of iterations.

        recycled_variance_estimate[k] = sum_i lambda_i (variance_estimate[i]
        + (recycled_mean_estimate[k] - mean_estimate[i])^2), over i <= k. Call
        :meth:`recycle_mean` first.
        """

        recycled_estimates = np.zeros([smc_statistics.K, smc_statistics.dim])
        for k in range(smc_statistics.K):
            weights = self.combination_weights(smc_statistics.recycling_constants[: k + 1])
            correction = np.square(
                smc_statistics.recycled_mean_estimate[k] - smc_statistics.mean_estimate[: k + 1]
            )
            recycled_estimates[k] = weights @ (
                smc_statistics.variance_estimate[: k + 1, :] + correction
            )

        smc_statistics.recycled_variance_estimate = recycled_estimates
        return smc_statistics
