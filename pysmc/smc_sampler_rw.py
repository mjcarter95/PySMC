from time import time

import autograd.numpy as np
from tqdm import tqdm

from pysmc.smc_base import SMCBase
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel
from pysmc.lkernel.gaussian_mixture_lkernel import GaussianMixtureApproxLKernel
from pysmc.recycling.bnc import BNCRecycling
from pysmc.recycling.cess import CESSRecycling
from pysmc.recycling.ess import ESSRecycling
from pysmc.recycling.nc import NCRecycling
from pysmc.tempering.adaptive_tempering import AdaptiveTempering
from pysmc.tempering.linear_tempering import LinearTempering
from pysmc.recycling.pareto_dist import ParetoDist

try:
    from mpi4py import MPI

    mpi4py_installed = True
except ImportError:
    mpi4py_installed = False


class RWSMCSampler(SMCBase):
    """Random Walk SMC Sampler

    An SMC sampler that uses a Gaussian Random Walk to sample
    from the target distribution of interest.

    Attributes:
        K: Number of iterations.
        N: Number of particles.
        target: Target distribution of interest.
        forward_kernel: Forward kernel used to propagate samples.
        sample_proposal: Distribution to draw the initial samples from (q0).
        lkernel: Approximation method for the optimum L-kernel.
        recycling: Particle recycling method.
    """

    def __init__(
        self,
        K: int,
        N: int,
        target,
        forward_kernel,
        sample_proposal,
        lkernel="asymptotic",
        tempering=None,
        recycling=None,
        verbose: bool = False,
        rng = np.random.default_rng(),
        comm=None,
    ):
        SMCBase.__init__(
            self,
            K,
            N,
            target,
            forward_kernel,
            sample_proposal,
            lkernel,
            tempering,
            recycling,
            verbose,
            rng,
            comm,
        )
        self.pareto_lw = []
        self.pareto_kss = []


    def sample(
        self,
        resample=True,
        mh_weights=False,
        uniform_initial_weights=False,
        rejected_samples=False,
        save_samples=False,
        trace_ancestors=False,
        show_progress=True,
    ):
        """
        Sample from the target distribution using an SMC sampler.

        Args:
            resample: Whether to resample at each iteration.
            mh_weights: Whether to use Metropolis-Hastings weights.
            uniform_initial_weights: Whether to use uniform initial weights.
            rejected_samples: Whether to save the rejected samples.
            save_samples: Whether to save the samples drawn at each iteration.
            trace_ancestors: Whether to save the ancestor indices from resampling (NOTE: must be run sequentially for now).
            show_progress: Whether to show the progress bar.
        """

        start_time = time()
        pareto_fitter = ParetoDist(comm=self.comm)

        # Tensors to hold samples drawn at each iteration
        if save_samples:
            self.x_saved = np.zeros([self.K + 1, self.N_local, self.target.dim])
            self.logw_saved = np.zeros([self.K + 1, self.N_local])

        # Tensor to hold ancestor indices from resampling
        if trace_ancestors:
            self.ancestor_indices = np.zeros([self.K + 1, self.N], dtype=int)

        # Draw initial samples from the sample proposal distribution
        x = self.sample_proposal.rvs(self.N_local)
        if self.target.dim == 1:
            x = x[:, np.newaxis]
        x_new = np.zeros([self.N_local, self.target.dim])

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
        logw_new = np.zeros(self.N_local)
        if uniform_initial_weights:
            logw = np.zeros(self.N) - np.log(self.N)
        else:
            p_logpdf_x = self.target.logpdf(x, phi=phi_new)
            q0_logpdf_x = self.sample_proposal.logpdf(x)
            logw = p_logpdf_x - q0_logpdf_x

        # Save initial samples
        if save_samples:
            self.x_saved[0] = x
            self.logw_saved[0] = logw

        if rejected_samples:
            rejected_x = np.zeros([self.N_local, self.target.dim])
            rejected_logw = np.zeros(self.N_local)

        # Only create the tqdm progress bar on rank zero
        if not self.comm or (self.comm and self.rank == 0):
            progress_bar = tqdm(total=self.K, desc=f"RW Sampling", disable=not show_progress)

        # Main sampling loop
        for k in range(self.K):
            # Record new temperature
            self.phi[k] = phi_new

             # Store old normalised weights for CESS recycling
            if isinstance(self.recycling, CESSRecycling) or isinstance(self.recycling, BNCRecycling):
                wn_old = wn.copy() if k > 0 else np.zeros(self.N_local)

            # Normalise importance weights and calculate the log likelihood
            wn, self.log_likelihood[k] = self.normalise_weights(logw)

            if self.recycling:
                p_lw, p_kss = pareto_fitter.pareto_fit(logw)
                self.pareto_lw.append(p_lw)
                self.pareto_kss.append(p_kss)
                if p_kss > 0.7:
                    # we should not perform recycling when the samples are bad
                    self.recycling_constant[k] = 0.0
                else:
                    # Calculate the recycling constant
                    if isinstance(self.recycling, ESSRecycling):
                        self.recycling_constant[k] = self.recycling.constant(wn)
                    elif isinstance(self.recycling, NCRecycling):
                        self.recycling_constant[k] = self.recycling.constant(logw)
                    elif isinstance(self.recycling, CESSRecycling):
                        self.recycling_constant[k] = self.recycling.constant(self.N, k, logw, wn, wn_old)
                    elif isinstance(self.recycling, BNCRecycling) and k == 0:
                        self.recycling_constant[k] = self.recycling.constant(logw, wn_old, None, None, k)

            # Estimate the mean and variance of the target distribution
            if rejected_samples and k > 0:
                _wn, _log_likelihood = self.normalise_weights(
                    np.hstack([logw, rejected_logw])
                )
                _x = np.vstack([x, rejected_x])
                self.mean_estimate[k], self.variance_estimate[k] = self.estimate(
                    _x, _wn
                )
            else:
                self.mean_estimate[k], self.variance_estimate[k] = self.estimate(x, wn)

            # Calculate the effective sample size and resample if necessary
            self.ess[k] = self.calculate_ess(wn)
            if resample and self.ess[k] < self.N / 2:
                if self.verbose and (
                    (self.comm and self.comm.rank == 0)
                    or not self.comm
                ):
                    print(f"Resampling iteration {k} with ESS {self.ess[k]}")
                self.resampled[k] = True
                x, logw = self.resample(x, wn, self.log_likelihood[k], k)

            # Propogate particles through the forward kernel
            x_new = self.forward_kernel.rvs(x, self.N_local, phi=phi_new)

            # Calculate number of accepted particles
            if self.comm:
                local_acceptance_count = np.sum(np.all(x_new != x, axis=1))
                global_acceptance_count = self.comm.allreduce(
                    local_acceptance_count, op=MPI.SUM
                )
                self.acceptance_rate[k] = global_acceptance_count / self.N * 100
            else:
                self.acceptance_rate[k] = (
                    np.sum(np.all(x_new != x, axis=1)) / self.N_local * 100
                )

            # Calculate the new temperature
            if self.tempering:
                phi_old = phi_new
                if isinstance(self.tempering, AdaptiveTempering):
                    p_logpdf_x_new_phi_old = self.target.logpdf(x_new, phi=phi_old)
                    args = [x_new, p_logpdf_x_new_phi_old, phi_old]
                elif isinstance(self.tempering, LinearTempering):
                    args = [k, self.K+1]
                phi_new = self.tempering.calculate_phi(args)
                if self.verbose and (
                    (self.comm  and self.comm.rank == 0)
                    or not self.comm
                ):
                    print(f"Temperature at iteration {k}: {phi_new}")

            # Extract the rejected samples and logw from x_new and logw
            if rejected_samples:
                rejected_x = x_new[np.all(x_new == x, axis=1)]
                rejected_logw = logw[np.all(x_new == x, axis=1)]

            # Calculate the new weights
            if self.lkernel == "asymptotic":
                if self.tempering:
                    # Evaluate the tempered target distribution
                    p_logpdf_x_phi_old = self.target.logpdf(x, phi=phi_old)
                    p_logpdf_x_phi_new = self.target.logpdf(x, phi=phi_new)

                    if mh_weights:
                        logw_new = np.where(
                            np.all(x_new != x, axis=1),
                            logw + p_logpdf_x_phi_new - p_logpdf_x_phi_old,
                            logw,
                        )
                    else:
                        logw_new = logw + p_logpdf_x_phi_new - p_logpdf_x_phi_old
                else:
                    logw_new = logw
            else:
                # Evaluate the target distribution, l kernel and forward kernel
                p_logpdf_x = self.target.logpdf(x)
                p_logpdf_xnew = self.target.logpdf(x_new)

                if (isinstance(self.lkernel, GaussianApproxLKernel) or
                        isinstance(self.lkernel, GaussianMixtureApproxLKernel)):
                    lkernel_logpdf = self.lkernel.calculate_rw(x, x_new)
                    q_logpdf = self.forward_kernel.logpdf(x, x_new)

                    logw_new = (
                        logw + p_logpdf_xnew - p_logpdf_x + lkernel_logpdf - q_logpdf
                    )
                elif isinstance(self.lkernel, ForwardLKernel):
                    logw_new = logw + p_logpdf_xnew - p_logpdf_x

            # Calculate Bias Normalising recycling constant
            if isinstance(self.recycling, BNCRecycling) and k > 0:
                self.recycling_constant[k] = self.recycling.constant(logw, wn, x_new, x, k)

            # Update x and logw
            x = x_new.copy()
            logw = logw_new.copy()

            if save_samples:
                self.x_saved[k + 1] = x_new.copy()
                self.logw_saved[k + 1] = logw_new.copy()

            if not self.comm or (self.comm and self.rank == 0):
                progress_bar.update(1)

        if not self.comm or (self.comm and self.rank == 0):
            progress_bar.close()

        # Calculate recycling constant, log likelihood, estimated quantities and ESS at the final iteration
        # Store old normalised weights for CESS recycling
        if isinstance(self.recycling, CESSRecycling) or isinstance(self.recycling, BNCRecycling):
            wn_old = wn.copy()

        # Normalise importance weights and calculate the log likelihood
        wn, self.log_likelihood[self.K] = self.normalise_weights(logw)

        if self.recycling:
            p_lw, p_kss = pareto_fitter.pareto_fit(logw)
            self.pareto_lw.append(p_lw)
            self.pareto_kss.append(p_kss)
            # Calculate the recycling constant
            if p_kss > 0.7:
                # we should not perform recycling when the samples are bad
                self.recycling_constant[self.K] = 0.0
            else:
                if isinstance(self.recycling, ESSRecycling):
                    self.recycling_constant[self.K] = self.recycling.constant(wn)
                elif isinstance(self.recycling, NCRecycling):
                    self.recycling_constant[self.K] = self.recycling.constant(logw)
                elif isinstance(self.recycling, CESSRecycling):
                    self.recycling_constant[self.K] = self.recycling.constant(self.N, k, logw, wn, wn_old)
                elif isinstance(self.recycling, BNCRecycling):
                    self.recycling_constant[self.K] = self.recycling.constant(logw, wn, x_new, x, k)

        # Estimate the mean and variance of the target distribution
        self.mean_estimate[self.K], self.variance_estimate[self.K] = self.estimate(x, wn)

        # Calculate the effective sample size and resample if necessary
        self.ess[self.K] = self.calculate_ess(wn)

        self.phi[self.K] = phi_new

        if self.recycling:
            # Recycle the mean and variance estimates
            self.recycled_mean_estimate = self.recycling.recycle_mean(
                self.mean_estimate, self.recycling_constant
            )
            self.recycled_variance_estimate = self.recycling.recycle_variance(
                self.variance_estimate,
                self.mean_estimate,
                self.recycled_mean_estimate,
                self.recycling_constant,
            )

        self.run_time = time() - start_time
