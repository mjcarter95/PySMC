import autograd.numpy as np
from scipy.stats import multivariate_normal

from .utils import rw_accept_reject


class RandomWalkProposal:
    """Random Walk Proposal

    Propagate samples using a Gaussian random walk proposal.

    Attributes:
        D: Dimensionality of the system.
        target: Target distribution of interest.
    """

    def __init__(
        self, target, cov: float = 1.0, accept_reject: bool = False, rng=np.random.default_rng()
    ):
        self.target = target  # Target distribution of interest
        self.cov = cov  # Covariance of the Gaussian noise
        self.accept_reject = accept_reject  # Whether to accept or reject the proposed sample
        self.rng = rng  # Random number generator

        cov_matrix = np.multiply(np.eye(self.target.dim), self.cov)
        self.dist = multivariate_normal(np.zeros(self.target.dim), cov_matrix, seed=self.rng)

    def rvs(self, x_cond, N: int, phi: float = 1.0):
        """
        Description:
            Propogate a set of samples using Gaussian random walk.

        Args:
            x_cond: Current particle positions.
            N: Number of particles to sample.

        Returns:
            x_prime: Updated particle positions.
        """

        # Propose a new sample
        N = len(x_cond)
        rnd_values = self.dist.rvs(N)
        if self.target.dim == 1:
            rnd_values = rnd_values[:, np.newaxis]
        x_proposed = x_cond + rnd_values

        if self.accept_reject:
            accepted = rw_accept_reject(
                self.target.logpdf, self.logpdf, x_cond, x_proposed, phi=phi, rng=self.rng
            )

            x_proposed[~accepted] = x_cond[~accepted]
    
        return x_proposed

    def logpdf(self, x, x_new):
        """
        Description:
            Calculate the log probability of the forward kernel.

        Args:
            x: Current particle positions.
            x_new: New particle positions.

        Returns:
            log_prob: Log probability of the forward kernel.
        """

        return self.dist.logpdf(x_new - x)
