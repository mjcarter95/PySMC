import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.stats import multivariate_normal

from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel, add_relative_ridge

# Floor on 1 - beta q below which a particle's leave-one-out fit is treated as degenerate and
# evaluated directly instead of by the rank-1 update.
DEGENERATE_TOLERANCE = 1e-8


class GaussianApproxLOOLKernel(GaussianApproxLKernel):
    """Leave-one-out Gaussian L-kernel

    The Gaussian approximation of the optimal L-kernel [1], fitted for each particle to all the
    other particles: particle i's L-kernel density uses the mean and covariance of the joint
    sample with particle i left out. The plain Gaussian L-kernel fits every particle into its
    own density, which biases the normalising-constant estimate by O(1/N); leaving the particle
    out removes that dependence.

    [1] Green, P., Moore, R., Jackson, R., Li, J. and Maskell, S. (2020).
    Increasing the efficiency of Sequential Monte Carlo samplers through the
    use of approximately optimal L-kernels.

    Each leave-one-out fit is a rank-1 downdate of the full fit, so all N densities follow in
    closed form from one factorisation, in O(N d^2) rather than the O(N^2 d^2) of N refits.
    With n particles in the fit, mean m, unbiased covariance S / (n - 1) and d_i = X_i - m:

    - the leave-one-out mean is m - d_i / (n - 1), and its covariance is
      A - beta d_i d_i^T, with A = S / (n - 2) and beta = n / ((n - 1)(n - 2));
    - conditioning on Z, the leave-one-out conditional covariance is B - beta s w_i w_i^T,
      where B is the conditional covariance of A, w_i = d_y - A_yz A_zz^-1 d_z is d_y's
      residual given d_z, and s = 1 / (1 - beta d_z^T A_zz^-1 d_z) (Sherman-Morrison);
    - particle i's residual from its conditional mean is n / (n - 1) s w_i.

    The ridge of :class:`GaussianApproxLKernel` is added to B, scaled by the full fit's
    marginal variances, so it is the same for every particle. Particles are excluded from the
    fit, and get density -inf, under the same rule as for the Gaussian L-kernel. Under MPI the
    fit is over the particles on every process, so each particle is left out of the global fit.
    A particle that the others cannot span (1 - beta d_z^T A_zz^-1 d_z near 0) is evaluated by
    forming its leave-one-out covariance directly.
    """

    def _conditional_logpdf(self, smc_state, Y, Z, finite, mu_X, cov_X):
        """Log density of each particle's Y under the Gaussian fitted to the other particles,
        conditional on its Z. Excluded particles get -inf."""
        dim = smc_state.target.dim
        n = self.executor.sum(np.sum(finite))
        if n < 3:
            raise ValueError(
                "The leave-one-out Gaussian L-kernel needs at least 3 particles whose move "
                f"could be evaluated (finite log density and values), but only {n} of "
                f"{smc_state.num_particles} have them."
            )

        beta = n / ((n - 1) * (n - 2))
        A = cov_X * (n - 1) / (n - 2)
        A_yy, A_yz = A[:dim, :dim], A[:dim, dim:]
        A_zy, A_zz = A[dim:, :dim], A[dim:, dim:]
        A_zz_pinv = np.linalg.pinv(A_zz)
        gain = A_yz @ A_zz_pinv
        B = add_relative_ridge(A_yy - gain @ A_zy, cov_X[:dim, :dim])
        chol = np.linalg.cholesky(B)
        logdet_B = 2.0 * np.sum(np.log(np.diag(chol)))

        lkernel_pdf = np.full(smc_state.num_particles_local, -np.inf)
        if not np.any(finite):
            return lkernel_pdf
        D_y = Y[finite] - mu_X[:dim]
        D_z = Z[finite] - mu_X[dim:]

        q_z = np.einsum("ij,jk,ik->i", D_z, A_zz_pinv, D_z)
        one_minus_bq = 1.0 - beta * q_z
        W = D_y - D_z @ gain.T
        t = np.sum(np.square(solve_triangular(chol, W.T, lower=True)), axis=0)
        s = 1.0 / np.where(one_minus_bq > DEGENERATE_TOLERANCE, one_minus_bq, 1.0)
        u = 1.0 - beta * s * t
        ok = (one_minus_bq > DEGENERATE_TOLERANCE) & (u > DEGENERATE_TOLERANCE)

        c = n / (n - 1)
        u_ok = np.where(ok, u, 1.0)
        quad = np.square(c * s) * t / u_ok
        logpdf = -0.5 * (dim * np.log(2 * np.pi) + logdet_B + np.log(u_ok) + quad)

        for j in np.flatnonzero(~ok):
            logpdf[j] = self._direct_logpdf(D_y[j], D_z[j], A, beta, c, cov_X[:dim, :dim], dim)

        lkernel_pdf[finite] = logpdf
        return lkernel_pdf

    @staticmethod
    def _direct_logpdf(d_y, d_z, A, beta, c, marginal_yy, dim):
        """One particle's leave-one-out conditional density, by forming its fit explicitly."""
        d = np.concatenate([d_y, d_z])
        C = A - beta * np.outer(d, d)
        C_yy, C_yz = C[:dim, :dim], C[:dim, dim:]
        C_zy, C_zz = C[dim:, :dim], C[dim:, dim:]
        gain = C_yz @ np.linalg.pinv(C_zz)
        cov = add_relative_ridge(C_yy - gain @ C_zy, marginal_yy)
        # The residuals from the leave-one-out mean are c d
        residual = c * (d_y - gain @ d_z)
        try:
            factor = cho_factor(cov, lower=True)
        except np.linalg.LinAlgError:
            return float(multivariate_normal.logpdf(residual, cov=cov, allow_singular=True))
        logdet = 2.0 * np.sum(np.log(np.diag(factor[0])))
        quad = residual @ cho_solve(factor, residual)
        return -0.5 * (dim * np.log(2 * np.pi) + logdet + quad)
