import autograd.numpy as np
import warnings

from mpi4py import MPI


class SMCBase:
    def __init__(
        self,
        K: int,
        N: int,
        target,
        forward_kernel,
        sample_proposal,
        tempering=None,
        lkernel=None,
        recycling=None,
        verbose: bool = False,
        seed: int = None,
        comm = None,

    ):
        self.K = K  # Number of iterations
        self.N = N  # Number of particles
        self.target = target  # Target distribution
        self.forward_kernel = forward_kernel  # Forward kernel distribution
        self.sample_proposal = sample_proposal  # Initial sample proposal distribution
        self.tempering = tempering  # Tempering scheme
        self.lkernel = lkernel  # L-kernel distribution
        self.recycling = recycling  # Recycling scheme
        self.verbose = verbose  # Show stdout
        self.seed = seed  # Random seed
        self.comm = comm  # MPI communicator
    
        if comm is not None:
            self.rank = self.comm.Get_rank()
            self.size = self.comm.Get_size()

            self.N_rounded = 2 ** int(np.ceil(np.log2(N)))
            if self.N_rounded != N:
                if self.rank == 0:
                    warnings.warn(f"Warning: Rounding N to the nearest power of two ({self.N_rounded}).")

            self.N_local = self.N_rounded // self.size
        else:
            self.N_local = self.N

        # Hold etimated quantities and diagnostic metrics
        if hasattr(self.target, "constrained_dim"):
            self.mean_estimate = np.zeros([self.K, self.target.constrained_dim])
            self.recycled_mean_estimate = np.zeros([self.K, self.target.constrained_dim])
            self.variance_estimate = np.zeros([self.K, self.target.constrained_dim])
            self.recycled_variance_estimate = np.zeros([self.K, self.target.constrained_dim])
        else:
            self.mean_estimate = np.zeros([self.K, self.target.dim])
            self.recycled_mean_estimate = np.zeros([self.K, self.target.dim])
            self.variance_estimate = np.zeros([self.K, self.target.dim])
            self.recycled_variance_estimate = np.zeros([self.K, self.target.dim])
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
        if self.comm is not None:
            max_logw = self.comm.allreduce(np.max(logw[indices]), op=MPI.MAX)
        else:
            max_logw = np.max(logw[indices])
        logw[indices] = logw[indices] - max_logw
        weights = np.exp(logw)
        if self.comm is not None:
            likelihood = self.comm.allreduce(np.sum(weights), op=MPI.SUM)
        else:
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

        if self.comm is not None:
            ess = 1 / self.comm.allreduce(np.sum(np.square(wn)), op=MPI.SUM)

        else:
            ess = 1 / np.sum(np.square(wn))

        return ess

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

        if self.comm is not None:
            _wn = wn / np.sum(wn)
            i = np.linspace(0, self.N_local-1, self.N_local, dtype=int)
            i_new = np.random.choice(i, self.N_local, p=_wn)
            x_new = x[i_new]
        else:
            i = np.linspace(0, self.N_local-1, self.N_local, dtype=int)
            i_new = np.random.choice(i, self.N, p=wn)
            x_new = x[i_new]
        # logw_new = np.log(np.ones(self.N)) - self.N
        logw_new = (np.ones(self.N_local) * log_likelihood) - np.log(self.N_local)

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

        if hasattr(self.target, "constrained_dim"):
            dim = self.target.constrained_dim
            _x = self.target.constrain(x)
        else:
            dim = self.target.dim
            _x = x.copy()

        if self.comm is not None:
            mean = self.comm.allreduce(wn.T @ _x, op=MPI.SUM)
        else:
            mean = wn.T @ _x

        x_shift = _x - mean

        if self.comm is not None:
            var = self.comm.allreduce(wn.T @ np.square(x_shift), op=MPI.SUM)
        else:
            var = wn.T @ np.square(x_shift)

        return mean, var
