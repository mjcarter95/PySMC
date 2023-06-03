from typing import Tuple

import autograd.numpy as np


class SMCBase:
    def __init__(
        self,
        K: int,
        N: int,
        dim: int,
        target,
        forward_kernel,
        sample_proposal,
        tempering=None,
        lkernel=None,
        recycling=None,
        verbose: bool = False,
        seed: int = None,
    ):
        self.K = K  # Number of iterations
        self.N = N  # Number of particles
        self.dim = dim  # Dimensionality of the target
        self.target = target  # Target distribution
        self.forward_kernel = forward_kernel  # Forward kernel distribution
        self.sample_proposal = sample_proposal  # Initial sample proposal distribution
        self.tempering = tempering  # Tempering scheme
        self.lkernel = lkernel  # L-kernel distribution
        self.recycling = recycling  # Recycling scheme
        self.verbose = verbose  # Show stdout
        self.seed = seed  # Random seed

        # Hold etimated quantities and diagnostic metrics
        self.mean_estimate = np.zeros([self.K, self.dim])
        self.recycled_mean_estimate = np.zeros([self.K, self.dim])
        self.variance_estimate = np.zeros([self.K, self.dim])
        self.recycled_variance_estimate = np.zeros([self.K, self.dim])
        self.resampled = [False] * self.K
        self.ess = np.zeros(self.K)
        self.log_likelihood = np.zeros(self.K)
        self.recycling_constant = np.zeros(self.K)
        self.phi = np.zeros(self.K)
        self.acceptance_rate = np.zeros(self.K)

    def normalise_weights(self, logw):
        """
        Normalises the sample weights

        Args:
            logw: A list of sample weights on the log scale

        Returns:
            A list of normalised weights

        """

        indices = ~np.isneginf(logw)
        logw[indices] = logw[indices] - np.max(logw[indices])
        weights = np.exp(logw)
        likelihood = np.sum(weights)
        wn = weights / likelihood

        return wn, np.log(likelihood)  # type: ignore

    def calculate_ess(self, wn):
        """
        Calculate the effective sample size using the normalised
        sample weights.

        Args:
            wn: A list of normalised sample weights

        Return:
            The effective sample size
        """

        return 1 / np.sum(np.square(wn))

    def resample(self, x, wn, log_likelihood):
        """
        Resamples samples and their weights from the specified indexes

        Args:
            x: A list of samples to resample
            wn: A list of normalise sample weights to resample
            indexes: A list of the indexes of samples and weights to resample

        Returns:
            x_new: A list of resampled samples
            logw_new: A list of resampled weights
        """

        i = np.linspace(0, self.N-1, self.N, dtype=int)
        i_new = np.random.choice(i, self.N, p=wn)
        x_new = x[i_new]
        # logw_new = np.log(np.ones(self.N)) - self.N
        logw_new = (np.ones(self.N) * log_likelihood) - np.log(self.N)

        return x_new, logw_new

    def estimate(self, x, wn):
        """
        Description:
            Importance sampling estimate of the mean and variance of the
            target distribution.

        Args:
            x: Particle positions.
            wn: Normalised importance weights.

        Returns:
            mean_estimate: Estimated mean of the target distribution.
            variance_estimate: Estimated variance of the target distribution.
        """

        mean = wn.T @ x

        x_shift = x - mean
        if self.dim == 1:
            var = wn.T @ np.square(x_shift)
        else:
            var = np.zeros((self.dim, self.dim))
            for i in range(self.N):
                xv = x_shift[i][None, :]
                var += wn[i] * xv.T @ xv
            var = np.diagonal(var)

        return mean, var
