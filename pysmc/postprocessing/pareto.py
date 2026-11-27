"""Pareto k-hat diagnostic of importance weights.

The shape k of a generalised Pareto distribution fitted to the largest importance weights
estimates how heavy their tail is [1]. Below about 0.5 the weights have finite variance; up to
0.7 importance-sampling estimates are usually still reliable; above 0.7 they are unreliable,
and above 1 the weights don't have a finite mean.

Ported from the PSIS reference implementation [2] (``psislw`` and ``gpdfitnew``), keeping only
the tail fit: this module computes k-hat but doesn't smooth the weights. Ported to PySMC by
Yifan Zhou in #34.

[1] Vehtari, A., Simpson, D., Gelman, A., Yao, Y. and Gabry, J. (2024). Pareto smoothed
importance sampling. Journal of Machine Learning Research, 25(72).

[2] https://github.com/avehtari/PSIS/blob/master/py/psis.py
"""

import numpy as np

from pysmc.executor.base import gather_all

# Thresholds on k-hat from [1]
K_HAT_GOOD = 0.5
K_HAT_UNRELIABLE = 0.7


def _gpd_fit(x):
    """Empirical-Bayes estimate of the generalised Pareto (k, sigma) for sorted positive x.

    Zhang and Stephens (2009), with the weakly informative prior on k of [2]. Returns k with
    the sign convention where larger k is a heavier tail.
    """
    n = len(x)
    prior = 3
    m = 30 + int(np.sqrt(n))

    bs = 1 - np.sqrt(m / (np.arange(1, m + 1) - 0.5))
    bs /= prior * x[int(n / 4 + 0.5) - 1]
    bs += 1 / x[-1]

    ks = np.mean(np.log1p(-bs[:, None] * x), axis=1)
    log_lik = n * (np.log(-bs / ks) - ks - 1)
    w = 1 / np.sum(np.exp(log_lik - log_lik[:, None]), axis=1)
    keep = w >= 10 * np.finfo(float).eps
    w, bs = w[keep] / np.sum(w[keep]), bs[keep]

    b = np.sum(bs * w)
    k = np.mean(np.log1p(-b * x))
    sigma = -k / b
    # Weakly informative prior on k
    a = 10
    k = k * n / (n + a) + a * 0.5 / (n + a)
    return k, sigma


def pareto_khat(log_weights, r_eff=1.0):
    """Pareto k-hat of a set of importance weights, given as unnormalised log weights.

    Fits a generalised Pareto distribution to the largest M = ceil(min(N / 5,
    3 sqrt(N / r_eff))) weights, above the (M + 1)-th largest, as in PSIS [1, 2]. Non-finite
    log weights (-inf: zero weight) are left out.

    Args:
        log_weights: Log importance weights, (N,).
        r_eff: Relative efficiency N_eff / N of the draws: 1 for independent draws.

    Returns:
        k-hat; inf if there are too few weights to fit a tail (fewer than 5 in it); -inf if
        the largest weights are tied, so there is no tail (as with equal weights).
    """
    lw = np.asarray(log_weights, dtype=float)
    lw = lw[np.isfinite(lw)]
    n = len(lw)
    if n < 2:
        return np.inf
    lw = np.sort(lw - np.max(lw))
    tail_len = int(np.ceil(min(0.2 * n, 3 * np.sqrt(n / r_eff))))
    cutoff = max(lw[-tail_len - 1], np.log(np.finfo(float).tiny))
    if tail_len <= 4:
        return np.inf
    tail = lw[lw > cutoff]
    if len(tail) <= 4:
        return -np.inf
    k, _ = _gpd_fit(np.exp(tail) - np.exp(cutoff))
    return float(k)


def pareto_khat_of_state(smc_state, executor):
    """Pareto k-hat of the current importance weights of every particle on every process."""
    return pareto_khat(gather_all(smc_state.log_weights, executor))
