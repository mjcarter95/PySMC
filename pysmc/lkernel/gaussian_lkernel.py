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

    def calculate_rw(self, smc_state):
        """
        Description:
            Calculate the Forward Kernel approximation of the optimal L-kernel
            for a random walk proposal.

        Args:
            smc_state: The current state of the SMC sampler.

        Returns:
            log_pdf: The forward kernel approximation of the optimal L-kernel.

        """

        lkernel_pdf = np.zeros(smc_state.num_particles_local)

        # Collect x and x_new together into X
        X = np.hstack([smc_state.positions_old, smc_state.positions])

        # Estimate the mean and covariance matrix of X from the particles with finite values
        finite, mu_X, cov_X = self._fit(smc_state, X)

        # Find mean of the joint distribution (p(x, x_new))
        mu_x, mu_xnew = (
            mu_X[0 : smc_state.target.dim],
            mu_X[smc_state.target.dim : 2 * smc_state.target.dim],
        )

        # Find covariance matrix of joint distribution (p(x, x_new))
        (cov_x_x, cov_x_xnew, cov_xnew_x, cov_xnew_xnew) = (
            cov_X[0 : smc_state.target.dim, 0 : smc_state.target.dim],
            cov_X[0 : smc_state.target.dim, smc_state.target.dim : 2 * smc_state.target.dim],
            cov_X[smc_state.target.dim : 2 * smc_state.target.dim, 0 : smc_state.target.dim],
            cov_X[
                smc_state.target.dim : 2 * smc_state.target.dim,
                smc_state.target.dim : 2 * smc_state.target.dim,
            ],
        )

        # Variance of approximately optimal L-kernel
        cov = cov_x_x - cov_x_xnew @ np.linalg.pinv(cov_xnew_xnew) @ cov_xnew_x

        # Add a ridge, relative to the marginal variances, to avoid singularities
        cov = add_relative_ridge(cov, cov_x_x)

        # Define new L-kernel
        def L_logpdf_x(x, x_cond):

            # Mean of approximately optimal L-kernel
            mu = mu_x + cov_x_xnew @ np.linalg.pinv(cov_xnew_xnew) @ (x_cond - mu_xnew)

            # Find log pdf
            logpdf = multivariate_normal.logpdf(x, mu, cov)

            return logpdf

        lkernel_pdf[~finite] = -np.inf
        for i in np.flatnonzero(finite):
            lkernel_pdf[i] = L_logpdf_x(smc_state.positions_old[i], smc_state.positions[i])

        return lkernel_pdf  # type: ignore

    def calculate_hmc(self, smc_state):
        """
        Description:
            Calculate the Forward Kernel approximation of the optimal L-kernel
            for a Hamiltonian Monte Carlo (HMC) proposal.

        Args:
            smc_state: The current state of the SMC sampler.

        Returns:
            log_pdf: The forward kernel approximation of the optimal L-kernel.

        """

        lkernel_pdf = np.zeros(smc_state.num_particles_local)

        # Collect v_new and x_new together into X
        X = np.hstack([-smc_state.momenta, smc_state.positions])

        # Estimate the mean and covariance matrix of X from the particles with finite values
        finite, mu_X, cov_X = self._fit(smc_state, X)

        # Find mean of the joint distribution (p(v_-new, x_new))
        mu_negvnew, mu_xnew = (
            mu_X[0 : smc_state.target.dim],
            mu_X[smc_state.target.dim : 2 * smc_state.target.dim],
        )

        # Find covariance matrix of joint distribution (p(-v_new, x_new))
        (cov_negvnew_negv, cov_negvnew_xnew, cov_xnew_negvnew, cov_xnew_xnew) = (
            cov_X[0 : smc_state.target.dim, 0 : smc_state.target.dim],
            cov_X[0 : smc_state.target.dim, smc_state.target.dim : 2 * smc_state.target.dim],
            cov_X[smc_state.target.dim : 2 * smc_state.target.dim, 0 : smc_state.target.dim],
            cov_X[
                smc_state.target.dim : 2 * smc_state.target.dim,
                smc_state.target.dim : 2 * smc_state.target.dim,
            ],
        )

        # Variance of approximately optimal L-kernel
        cov = cov_negvnew_negv - cov_negvnew_xnew @ np.linalg.pinv(cov_xnew_xnew) @ cov_xnew_negvnew

        # Add a ridge, relative to the marginal variances, to avoid singularities
        cov = add_relative_ridge(cov, cov_negvnew_negv)

        # Define new L-kernel
        def L_logpdf_vnew(negvnew, x_new):

            # Mean of approximately optimal L-kernel
            mu = mu_negvnew + cov_negvnew_xnew @ np.linalg.pinv(cov_xnew_xnew) @ (x_new - mu_xnew)

            # Find log pdf
            logpdf = multivariate_normal.logpdf(negvnew, mu, cov)

            return logpdf

        lkernel_pdf[~finite] = -np.inf
        for i in np.flatnonzero(finite):
            lkernel_pdf[i] = L_logpdf_vnew(-smc_state.momenta[i], smc_state.positions[i])

        return lkernel_pdf  # type: ignore
