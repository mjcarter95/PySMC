import numpy as np
from scipy.special import logsumexp
from sklearn.mixture import GaussianMixture

from pysmc.executor.base import gather_all
from pysmc.executor.sequential import SequentialExecutor
from pysmc.lkernel.base import LKernelBase
from pysmc.lkernel.gaussian_lkernel import add_relative_ridge
from pysmc.random import Site, as_particle_random


def _gaussian_logpdf(residuals, cov):
    """Log density of N(0, cov) at each row of ``residuals``."""
    chol = np.linalg.cholesky(cov)
    solved = np.linalg.solve(chol, residuals.T)
    logdet = 2.0 * np.sum(np.log(np.diag(chol)))
    return -0.5 * (cov.shape[0] * np.log(2 * np.pi) + logdet + np.sum(np.square(solved), axis=0))


class GaussianMixtureApproxLKernel(LKernelBase):
    """Gaussian-mixture L-kernel

    The Gaussian-mixture approximation of the optimal L-kernel presented in [1], based on the
    code in [2]. A mixture of ``n_components`` Gaussians is fitted to the joint sample of
    (Y, Z), where Y is the old position for a random-walk move and the negated final momentum
    for an HMC move, and Z is the new position. The L-kernel is the mixture's conditional
    p(Y | Z): a mixture of the components' Gaussian conditionals, weighted by each component's
    responsibility for Z.

    [1] Green, P., Moore, R., Jackson, R., Li, J. and Maskell, S. (2020).
    Increasing the efficiency of Sequential Monte Carlo samplers through the
    use of approximately optimal L-kernels.

    [2] https://github.com/plgreenLIRU/SMC_approx_optL

    The mixture is fitted by EM (scikit-learn's ``GaussianMixture``, k-means++ initialisation)
    at every weight update, which costs far more than the single Gaussian fit. Under MPI the
    particles from every process are gathered and each process fits the same mixture from the
    same seed, broadcast from rank 0. As for :class:`GaussianApproxLKernel`, particles with a
    non-finite log density or values are left out of the fit and get density -inf, and each
    component's conditional covariance gets a ridge relative to its marginal variances.

    Args:
        n_components: Number of mixture components.
        executor: Executor to run on. Defaults to a single process.
        rng: Keyed random numbers (:class:`~pysmc.random.ParticleRandom`, or a seed or
            Generator for one) that seed each EM fit. Defaults to fresh OS entropy.
        max_iter: Maximum number of EM iterations per fit.
        tol: EM convergence tolerance.
        reg_covar: Floor added to the diagonal of each component's covariance, relative to the
            sample variance in each dimension (scikit-learn's ``reg_covar`` on standardised
            values).
    """

    def __init__(
        self, n_components=2, executor=None, rng=None, max_iter=500, tol=1e-4, reg_covar=1e-6
    ):
        if n_components < 1:
            raise ValueError(f"n_components must be at least 1, got {n_components}.")
        if executor is None:
            executor = SequentialExecutor()
        self.n_components = n_components
        self.executor = executor
        self.rng = as_particle_random(rng)
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar

    def _fit(self, smc_state, X):
        """Fit the mixture to the finite rows of X on every process.

        Returns the per-particle mask of included particles and the fitted mixture.
        """
        finite = np.all(np.isfinite(X), axis=1) & np.isfinite(smc_state.log_pdfs)
        X_all = gather_all(X[finite], self.executor).reshape(-1, X.shape[1])
        if X_all.shape[0] < 2 * self.n_components:
            raise ValueError(
                f"The Gaussian-mixture L-kernel with {self.n_components} components needs at "
                f"least {2 * self.n_components} particles whose move could be evaluated "
                f"(finite log density and values), but only {X_all.shape[0]} of "
                f"{smc_state.num_particles} have them."
            )
        # The same seed on every process, with no broadcast: a population draw
        seed = int(self.rng.population_integers(self.rng.advance(), Site.LKERNEL_FIT, 0, 2**31 - 1))
        # Fit on standardised values, so reg_covar is relative to each dimension's variance
        scale = np.std(X_all, axis=0)
        scale = np.where(np.isfinite(scale) & (scale > 0), scale, 1.0)
        mixture = GaussianMixture(
            n_components=self.n_components,
            covariance_type="full",
            max_iter=self.max_iter,
            tol=self.tol,
            reg_covar=self.reg_covar,
            init_params="k-means++",
            random_state=seed,
        ).fit(X_all / scale)
        mixture.means_ = mixture.means_ * scale
        mixture.covariances_ = mixture.covariances_ * np.outer(scale, scale)
        return finite, mixture

    def _conditional_logpdf(self, smc_state, Y, Z, finite, mixture):
        """Log density of each particle's Y under the mixture's conditional given its Z."""
        d = smc_state.target.dim
        lkernel_pdf = np.full(smc_state.num_particles_local, -np.inf)
        if not np.any(finite):
            return lkernel_pdf
        Y, Z = Y[finite], Z[finite]

        # p(y | z) = sum_c pi_c N(z; c) N(y; c | z) / sum_c pi_c N(z; c)
        log_weight_z = np.empty((Y.shape[0], self.n_components))
        log_conditional = np.empty((Y.shape[0], self.n_components))
        for c in range(self.n_components):
            mean, cov = mixture.means_[c], mixture.covariances_[c]
            mu_y, mu_z = mean[:d], mean[d:]
            cov_yy, cov_yz = cov[:d, :d], cov[:d, d:]
            cov_zy, cov_zz = cov[d:, :d], cov[d:, d:]
            gain = cov_yz @ np.linalg.pinv(cov_zz)
            cond_cov = add_relative_ridge(cov_yy - gain @ cov_zy, cov_yy)
            log_weight_z[:, c] = np.log(mixture.weights_[c]) + _gaussian_logpdf(Z - mu_z, cov_zz)
            log_conditional[:, c] = _gaussian_logpdf(Y - mu_y - (Z - mu_z) @ gain.T, cond_cov)

        lkernel_pdf[finite] = logsumexp(log_weight_z + log_conditional, axis=1) - logsumexp(
            log_weight_z, axis=1
        )
        return lkernel_pdf

    def calculate_rw(self, smc_state):
        """Log density of each old position under the L-kernel, given the new position.

        Args:
            smc_state: The current state of the SMC sampler.

        Returns:
            The L-kernel log density for each of this process's particles.
        """
        X = np.hstack([smc_state.positions_old, smc_state.positions])
        finite, mixture = self._fit(smc_state, X)
        return self._conditional_logpdf(
            smc_state, smc_state.positions_old, smc_state.positions, finite, mixture
        )

    def calculate_hmc(self, smc_state):
        """Log density of each negated final momentum under the L-kernel, given the new
        position.

        Args:
            smc_state: The current state of the SMC sampler.

        Returns:
            The L-kernel log density for each of this process's particles.
        """
        X = np.hstack([-smc_state.momenta, smc_state.positions])
        finite, mixture = self._fit(smc_state, X)
        return self._conditional_logpdf(
            smc_state, -smc_state.momenta, smc_state.positions, finite, mixture
        )
