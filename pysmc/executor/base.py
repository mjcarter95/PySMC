import numpy as np


def gather_all(x, executor):
    """Concatenate a per-particle array from every process, in rank order."""
    gathered = executor.gather(np.asarray(x))
    if isinstance(gathered, list):
        return np.concatenate([np.atleast_1d(g) for g in gathered])
    return np.asarray(gathered)


class ExecutorBase:
    """Collective operations over the particles of every process.

    The reductions over the particles (:meth:`total` and those built on it) sum over this
    process's particles, then over the processes. Floating-point addition isn't associative,
    so a different number of processes changes the result in the last bits only (about 1e-15
    relative). They take one row per particle on this process; a particle is left out by
    masking it (a zero weight, ``where=False``).
    """

    def __init__(self):
        self.num_procs = 1
        self.rank = 0

    # ------------------------------------------------------------------ collectives
    def max(self, x):
        pass

    def sum(self, x):
        """Elementwise sum of ``x`` over the processes."""
        pass

    def exscan(self, x):
        """Sum of ``x`` over the processes before this one (0 on the first)."""
        pass

    def gather(self, x):
        pass

    def bcast(self, x):
        pass

    # ------------------------------------------------------------------ reductions
    def total(self, x):
        """Sum of the per-particle array ``x`` along axis 0, over the particles of every process."""
        return self.sum(np.sum(np.asarray(x), axis=0))

    def weighted_sum(self, x, w):
        """Sum over all particles of ``w[i] * x[i]``."""
        return self.sum(np.asarray(w).T @ np.asarray(x))

    def logsumexp(self, x, where=None):
        """``log(sum(exp(x)))`` over the particles of every process where ``where`` is True.

        The largest value is subtracted first, so the sum doesn't overflow. With no particle
        selected, or all at ``-inf``, it is ``-inf``.
        """
        x = np.asarray(x, dtype=float)
        if where is not None:
            x = np.where(where, x, -np.inf)
        top = self.max(np.max(x) if x.size else -np.inf)
        if not np.isfinite(top):
            # -inf (nothing to add), +inf or NaN, as the sum itself would be
            return float(top)
        with np.errstate(under="ignore"):
            return float(top + np.log(self.total(np.exp(x - top))))

    def weighted_mean_covar(self, X, w):
        """Weighted mean and covariance of the rows of ``X`` over all processes.

        As ``np.average`` and ``np.cov(aweights=w)``: the mean is sum(w x) / sum(w) and the
        covariance is normalised by v1 - v2 / v1, with v1 = sum(w) and v2 = sum(w^2), the
        unbiased estimate for equal weights.
        """
        X, w = np.asarray(X, dtype=float), np.asarray(w, dtype=float)
        v1 = self.total(w)
        v2 = self.total(np.square(w))
        mean = self.weighted_sum(X, w) / v1
        shifted = X - mean
        scatter = self.sum((w[:, np.newaxis] * shifted).T @ shifted)
        return mean, scatter / (v1 - v2 / v1)

    def ess(self, normalised_weights):
        """Effective sample size, 1 / sum(w^2), of weights that sum to 1 over all processes."""
        return 1 / self.total(np.square(normalised_weights))

    def barrier(self):
        pass
