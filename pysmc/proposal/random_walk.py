import autograd.numpy as np

from scipy.stats import multivariate_normal


class RandomWalkProposal:
    """Random Walk Proposal

    Propagate samples using a Gaussian random walk proposal.

    Attributes:
        D: Dimensionality of the system.
        target: Target distribution of interest.
    """

    def __init__(
        self, target, dim: int, cov: float = 1.0,
    ):
        self.target = target  # Target distribution of interest
        self.dim = dim  # Dimensionality of the target
        self.cov = cov  # Covariance of the Gaussian noise

        cov_matrix = np.multiply(np.eye(self.dim), self.cov)
        self.dist = multivariate_normal(np.zeros(self.dim), cov_matrix)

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
        x_proposed = x_cond + self.dist.rvs(N)

        # Calculate the acceptance ratio
        log_acceptance_ratio = (
            self.target.logpdf(x_proposed, phi=phi)
            - self.target.logpdf(x_cond, phi=phi)
            + self.logpdf(x_cond, x_proposed)
            - self.logpdf(x_proposed, x_cond)
        )

        # Accept or reject the proposed sample
        accepted = np.log(np.random.uniform()) < log_acceptance_ratio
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
