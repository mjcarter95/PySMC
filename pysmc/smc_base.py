import warnings

import autograd.numpy as np
from scipy.special import logsumexp

try:
    from mpi4py import MPI

    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False

try:
    from smccomponents.resample import continuous as systematic_resample

    smccomponents_installed = True
except ImportError:
    smccomponents_installed = False    

from pysmc.utils import log_sum_exp
from pysmc.tempering.adaptive_tempering import AdaptiveTempering
from pysmc.tempering.linear_tempering import LinearTempering
from pysmc.lkernel.asymptotic_lkernel import AsymptoticLKernel


class SMCBase:
    def __init__(
        self,
        K: int,
        N: int,
        target,
        forward_kernel,
        sample_proposal,
        lkernel,
        tempering=None,
        recycling=None,
        verbose: bool = False,
        rng = np.random.default_rng(),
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
        self.rng = rng  # Random number generator
        self.comm = comm  # MPI communicator
    
        if comm and mpi4py_installed:
            self.rank = self.comm.Get_rank()
            self.size = self.comm.Get_size()

            if not np.log2(self.size).is_integer():
                raise ValueError("Number of processors must be a power of two.")

            self.N_rounded = 2 ** int(np.ceil(np.log2(N)))
            if self.N_rounded != N:
                if self.rank == 0:
                    warnings.warn(f"Warning: Rounding N to the nearest power of two ({self.N_rounded}).")

            self.N_local = self.N_rounded // self.size
            self.N = self.N_rounded
        else:
            self.N_local = self.N

        if self.lkernel == None:
            self.lkernel = AsymptoticLKernel(
                self.target, self.tempering, mh_weights=False
            )
            warnings.warn("Warning: No L-kernel specified. Using asymptotic L-kernel.")

        if self.lkernel == "asymptotic" and self.forward_kernel.accept_reject == False:
            warnings.warn("Warning: Accept-reject is false and therefore not a valid MCMC kernel. Setting accept-reject to true.")
            self.forward_kernel.accept_reject = True

        # Hold etimated quantities and diagnostic metrics
        if hasattr(self.target, "constrained_dim"):
            self.mean_estimate = np.zeros([self.K + 1, self.target.constrained_dim])
            self.recycled_mean_estimate = np.zeros([self.K + 1, self.target.constrained_dim])
            self.variance_estimate = np.zeros([self.K + 1, self.target.constrained_dim])
            self.recycled_variance_estimate = np.zeros([self.K + 1, self.target.constrained_dim])
        else:
            self.mean_estimate = np.zeros([self.K + 1, self.target.dim])
            self.recycled_mean_estimate = np.zeros([self.K + 1, self.target.dim])
            self.variance_estimate = np.zeros([self.K + 1, self.target.dim])
            self.recycled_variance_estimate = np.zeros([self.K + 1, self.target.dim])
        self.resampled = [False] * (self.K + 1)  # Whether samples have been resampled
        self.ess = np.zeros(self.K + 1)  # Effective sample size
        self.log_likelihood = np.zeros(self.K + 1)  # Log likelihood
        self.recycling_constant = np.zeros(self.K + 1)  # Recycling constant
        self.phi = np.zeros(self.K + 1)  # Phi
        self.acceptance_rate = np.zeros(self.K)  # Acceptance rate
        self.run_time = None  # Run time

    def initialise_sampler(self, uniform_initial_weights=False):
        x = self.sample_proposal.rvs(self.N_local)
        if self.target.dim == 1:
            x = x[:, np.newaxis]

        # Calculate the initial temperature
        phi_old, phi_new = (0.0, 0.0) if self.tempering else (1.0, 1.0)
        if self.tempering:
            if isinstance(self.tempering, AdaptiveTempering):
                p_logpdf_x_phi = self.target.logpdf(x, phi=phi_old)
                args = [x, p_logpdf_x_phi, phi_old]
            elif isinstance(self.tempering, LinearTempering):
                args = [0, self.K+1]
            phi_new = self.tempering.calculate_phi(args)
            if self.verbose and (
                (self.comm and self.comm.rank == 0)
                or not self.comm
            ):
                print(f"Initial temperature: {phi_new}")

        # Calculate the initial weights
        if uniform_initial_weights:
            logw = np.zeros(self.N) - np.log(self.N)
        else:
            p_logpdf_x = self.target.logpdf(x, phi=phi_new)
            q0_logpdf_x = self.sample_proposal.logpdf(x)
            logw = p_logpdf_x - q0_logpdf_x
    
        return x, logw, phi_old, phi_new


    def normalise_weights(self, logw):
        """
        Normalises the sample weights

        Args:
            logw: A list of sample weights on the log scale

        Returns:
            A list of normalised weights

        """

        index = ~np.isneginf(logw)

        if self.comm and mpi4py_installed:
            log_likelihood = log_sum_exp(logw[index])
        else:
            log_likelihood = logsumexp(logw[index])

        # Normalise the weights
        wn = np.zeros_like(logw)
        wn[index] = np.exp(logw[index] - log_likelihood)

        return wn, log_likelihood  # type: ignore

    def calculate_ess(self, wn):
        """
        Calculate the effective sample size using the normalised
        sample weights.

        Args:
            wn: A list of normalised sample weights

        Return:
            The effective sample size
        """

        if self.comm and mpi4py_installed:
            ess = 1 / self.comm.allreduce(np.sum(np.square(wn)), op=MPI.SUM)
        else:
            ess = 1 / np.sum(np.square(wn))

        return ess

    def calculate_acceptance_rate(self, x, x_new):
        if self.comm:
            local_acceptance_count = np.sum(np.all(x_new != x, axis=1))
            global_acceptance_count = self.comm.allreduce(
                local_acceptance_count, op=MPI.SUM
            )
            acceptance_rate = global_acceptance_count / self.N * 100
        else:
            acceptance_rate = (
                np.sum(np.all(x_new != x, axis=1)) / self.N_local * 100
            )

        return acceptance_rate

    def resample(self, x, wn, log_likelihood, k):
        """
        Resamples samples and their weights from the specified indexes. If running the SMC sampler
        in parallel using MPI, we resample locally on rank zero and then scatter the resampled
        samples to the other ranks.

        Args:
            x: A list of samples to resample
            wn: A list of normalise sample weights to resample
            indexes: A list of the indexes of samples and weights to resample

        Returns:
            x_new: A list of resampled samples
            logw_new: A list of resampled weights
        """

        # Resample x
        if self.comm and mpi4py_installed:
            if smccomponents_installed:
                x_new, logw_new = systematic_resample.resample(x, wn, self.N, self.N_local, self.comm, log_likelihood=log_likelihood, rng=self.rng)
                return x_new, logw_new
            else:
                _x = self.comm.gather(x, root=0)
                _wn = self.comm.gather(wn, root=0)

                if self.rank == 0:
                    _x = np.vstack(_x)
                    _wn = np.hstack(_wn)
                    i = np.linspace(0, self.N - 1, self.N, dtype=int)
                    i_new = self.rng.choice(i, self.N, p=_wn)
                    _x_new = _x[i_new]

                    sendbuf = [_x_new[i:i+self.N_local] for i in range(0, self.N, self.N_local)]

                else:
                    sendbuf = None

                x_new = self.comm.scatter(sendbuf, root=0)
        else:
            i = np.linspace(0, self.N_local-1, self.N_local, dtype=int)
            i_new = self.rng.choice(i, self.N_local, p=wn)
            if hasattr(self, "ancestor_indices"):
                self.ancestor_indices[k + 1] = i_new
            x_new = x[i_new]

        # Determine new weights
        logw_new = np.log(np.ones(self.N_local)) - np.log(self.N)
        # logw_new = (np.ones(self.N_local) * log_likelihood) - np.log(self.N)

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

        if hasattr(self.target, "constrain"):
            _x = self.target.constrain(x)
        else:
            _x = x.copy()

        if self.comm and mpi4py_installed:
            mean = self.comm.allreduce(wn.T @ _x, op=MPI.SUM)
        else:
            mean = wn.T @ _x

        x_shift = _x - mean

        if self.comm and mpi4py_installed:
            var = self.comm.allreduce(wn.T @ np.square(x_shift), op=MPI.SUM)
        else:
            var = wn.T @ np.square(x_shift)

        return mean, var
