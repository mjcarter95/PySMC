import numpy as np
from scipy.stats import multivariate_normal

from pysmc.executor.sequential import SequentialExecutor
from pysmc.lkernel.base import LKernelBase

# Ridge added to the L-kernel covariance, relative to the average marginal variance of the
# variable the L-kernel is a distribution over.
RELATIVE_RIDGE = 1e-6


def add_relative_ridge(cov, marginal_cov):
    """Symmetrise ``cov`` and add ``RELATIVE_RIDGE`` times trace(marginal_cov) / dim to it.

    ``cov`` is a conditional covariance, marginal_cov - C pinv(B) C^T. It can be exactly zero
    (after resampling onto one ancestor, the new momentum is a function of the new position) and
    rounding in the subtraction leaves errors of either sign on the scale of ``marginal_cov``,
    so the ridge is scaled by the marginal variances. A fixed ridge would be negligible for a
    target with large variances and would dominate one with tiny variances.
    """
    scale = np.trace(marginal_cov) / marginal_cov.shape[0]
    if not np.isfinite(scale) or scale <= 0:
        scale = 1.0
    return 0.5 * (cov + cov.T) + RELATIVE_RIDGE * scale * np.eye(cov.shape[0])


class GaussianApproxLKernel(LKernelBase):
    """Gaussian L Kernel

    The Gaussian approximation of the optimal L-kernel presented
    in [1]. This implementation is based on the code presented in [2].

    [1] Green, P., Moore, R., Jackson, R., Li, J. and Maskell, S. (2020).
    Increasing the efficiency of Sequential Monte Carlo samplers through the
    use of approximately optimal L-kernels.

    [2] https://github.com/plgreenLIRU/SMC_approx_optL

    The Gaussian is fitted to the particles whose move could be evaluated: those with a finite
    log target density and finite values. A particle whose HMC trajectory diverged ends with a
    log density of -inf, so it has zero weight anyway, and its momentum may be non-finite or
    astronomically large. It is left out of the fit, so it can't turn the shared covariance into
    NaN or inf, and its L-kernel density is -inf.
    """

    def __init__(self, executor=None):
        if executor is None:
            executor = SequentialExecutor()
        self.executor = executor

    def _fit(self, smc_state, X):
        """Mean and covariance of the rows of X, over the particles whose move could be evaluated.

        A particle is included if its log target density and its row of X are finite. Returns
        the per-particle mask of included particles, the mean and the covariance. Every
        included particle has the same weight, as before; under MPI the count is global.
        """
        finite = np.all(np.isfinite(X), axis=1) & np.isfinite(smc_state.log_pdfs)
        num_finite = self.executor.sum(np.sum(finite))
        if num_finite < 2:
            raise ValueError(
                "The Gaussian L-kernel needs at least 2 particles whose move could be evaluated "
                f"(finite log density and values), but only {num_finite} of "
                f"{smc_state.num_particles} have them. The proposal's step size may be too large."
            )
        weights = np.where(finite, 1.0 / num_finite, 0.0)
        mean, cov = self.executor.weighted_mean_covar(np.where(finite[:, None], X, 0.0), weights)
        if not np.all(np.isfinite(cov)):
            raise ValueError(
                "The Gaussian L-kernel's covariance overflowed: some particles have finite but "
                "extremely large positions or momenta. The proposal's step size may be too large."
            )
        return finite, mean, cov

    def _conditional_logpdf(self, smc_state, Y, Z, finite, mu_X, cov_X):
        """Log density of each particle's Y under the fitted Gaussian conditional on its Z.

        The joint Gaussian of (Y, Z) has mean ``mu_X`` and covariance ``cov_X``. Conditioning
        on Z gives the same covariance for every particle and a mean that is linear in Z, so
        the pseudo-inverse, the covariance and its factorisation are computed once and all the
        particles are evaluated in one call. Excluded particles get -inf.
        """
        d = smc_state.target.dim
        mu_y, mu_z = mu_X[:d], mu_X[d : 2 * d]
        cov_yy, cov_yz = cov_X[:d, :d], cov_X[:d, d : 2 * d]
        cov_zy, cov_zz = cov_X[d : 2 * d, :d], cov_X[d : 2 * d, d : 2 * d]

        # E[Y | Z] = mu_y + gain (Z - mu_z), and Cov[Y | Z] = cov_yy - gain cov_zy, plus a ridge
        # relative to the marginal variances to avoid singularities
        gain = cov_yz @ np.linalg.pinv(cov_zz)
        cov = add_relative_ridge(cov_yy - gain @ cov_zy, cov_yy)

        lkernel_pdf = np.full(smc_state.num_particles_local, -np.inf)
        if np.any(finite):
            means = mu_y + (Z[finite] - mu_z) @ gain.T
            lkernel_pdf[finite] = np.atleast_1d(
                multivariate_normal.logpdf(Y[finite] - means, mean=np.zeros(d), cov=cov)
            )
        return lkernel_pdf

    def calculate_rw(self, smc_state):
        """Log density of each old position under the L-kernel, given the new position.

        The L-kernel for a random-walk move is the Gaussian fitted to the joint distribution of
        the old and new positions, conditioned on the new position.

        Args:
            smc_state: The current state of the SMC sampler.

        Returns:
            The L-kernel log density for each of this process's particles.
        """
        X = np.hstack([smc_state.positions_old, smc_state.positions])
        finite, mu_X, cov_X = self._fit(smc_state, X)
        return self._conditional_logpdf(
            smc_state, smc_state.positions_old, smc_state.positions, finite, mu_X, cov_X
        )

    def calculate_hmc(self, smc_state):
        """Log density of each negated final momentum under the L-kernel, given the new position.

        The L-kernel for an HMC move is the Gaussian fitted to the joint distribution of the
        negated final momentum and the new position, conditioned on the new position.

        Args:
            smc_state: The current state of the SMC sampler.

        Returns:
            The L-kernel log density for each of this process's particles.
        """
        X = np.hstack([-smc_state.momenta, smc_state.positions])
        finite, mu_X, cov_X = self._fit(smc_state, X)
        return self._conditional_logpdf(
            smc_state, -smc_state.momenta, smc_state.positions, finite, mu_X, cov_X
        )
