import autograd.numpy as np
from sklearn.mixture import GaussianMixture as GMM_sk
from scipy.stats import multivariate_normal as Normal_PDF
from numpy.linalg import pinv

try:
    from mpi4py import MPI

    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False

from pysmc.utils import log_sum_exp, mpi_weighted_mean_covar
from pysmc.lkernel.base import LKernelBase


class GaussianMixtureApproxLKernel(LKernelBase):
    """Gaussian Mixture L Kernel

    The Gaussian Mixture approximation of the optimal L-kernel presented
    in [1]. This implementation is based on the code presented in [2].

    [1] Green, P., Moore, R., Jackson, R., Li, J. and Maskell, S. (2020).
    Increasing the efficiency of Sequential Monte Carlo samplers through the
    use of approximately optimal L-kernels.

    [2] https://github.com/plgreenLIRU/SMC_approx_optL

    Attributes:
        D: Dimensionality of the target distribution
    """

    def __init__(self,
                 target,
                 N: int,
                 n_components: int = 2,
                 comm=None):
        self.D = target.dim
        self.N = N
        self.comm = comm
        self.n_components = n_components

    def calculate_rw(self, x, x_new):
        """
        Description:
            Calculate the Forward Kernel approximation of the optimal L-kernel
            for a random walk proposal.

        Args:
            x: Current particle positions.
            x_new: New particle positions.

        Returns:
            log_pdf: The forward kernel approximation of the optimal L-kernel.

        Todo:
            Vectorize this function.
        """
        X = np.hstack([x, x_new])
        X_all = self.comm.allgather(X)
        if self.comm.Get_rank() == 0:
            X_all = np.concatenate(X_all, axis=0)
            # Fit Gaussian Mixture Model
            gmm = GMM_sk(n_components=self.n_components, max_iter=500, tol=1e-4, init_params='k-means++')
            gmm.fit(X_all)
            means = gmm.means_
            covariances = gmm.covariances_
            weights = gmm.weights_
        else:
            means = None
            covariances = None
            weights = None

        means_gather = self.comm.allgather(means)
        covariances_gather = self.comm.allgather(covariances)
        weights_gather = self.comm.allgather(weights)
        means = means_gather[0]
        covariances = covariances_gather[0]
        weights = weights_gather[0]

        D1 = self.D
        D2 = self.D

        # Initialise lists
        mu_11_list = []
        mu_22_list = []
        Sigma_11_list = []
        Sigma_12_list = []
        Sigma_21_list = []
        Sigma_22_list = []
        p_11 = []
        p_22 = []

        for c in range(self.n_components):
            # Split mean into individual components
            mu_11, mu_22 = means[c][0:D1], means[c][D1:D1 + D2]

            # Split covariance matrix into individual components
            (Sigma_11,
             Sigma_12,
             Sigma_21,
             Sigma_22) = (covariances[c][0:D1, 0:D1],
                          covariances[c][0:D1, D1:D1 + D2],
                          covariances[c][D1:D1 + D2, 0:D1],
                          covariances[c][D1:D1 + D2, D1:D1 + D2])

            mu_11_list.append(mu_11)
            mu_22_list.append(mu_22)
            Sigma_11_list.append(Sigma_11)
            Sigma_12_list.append(Sigma_12)
            Sigma_21_list.append(Sigma_21)
            Sigma_22_list.append(Sigma_22)

            # Create lists of marginal probability distributions
            p_11.append(Normal_PDF(mean=mu_11_list[c], cov=Sigma_11_list[c]))
            p_22.append(Normal_PDF(mean=mu_22_list[c], cov=Sigma_22_list[c]))

        lkernel_logpdf = np.zeros(x.shape[0])
        for i in range(x.shape[0]):
            x1 = x[i]
            x2 = x_new[i]

            # - - - - - Find weights of p(x1 | x2) - - - -
            # Array of components that will make up the denominator of our
            # conditional weights expression.
            weights_1_2 = np.zeros(self.n_components)
            for c in range(self.n_components):
                weights_1_2[c] = p_22[c].pdf(x2) * weights[c]
            weights_1_2 = weights_1_2 / np.sum(weights_1_2)

            # - - - - - Find Gaussian components of p(x1 | x2) - - - -
            pdf = 0.0
            for c in range(self.n_components):
                mu = mu_11_list[c] + Sigma_12_list[c] @ pinv(Sigma_22_list[c]) @ (x2 - mu_22_list[c])
                Sigma = Sigma_11_list[c] - Sigma_12_list[c] @ pinv(Sigma_22_list[c]) @ Sigma_21_list[c]
                # Calculate pdf, p(x1 | x2)
                pdf += (weights_1_2[c] * Normal_PDF(mean=mu, cov=Sigma).pdf(x1))
            lkernel_logpdf[i] = np.log(pdf)

        return lkernel_logpdf  # type: ignore