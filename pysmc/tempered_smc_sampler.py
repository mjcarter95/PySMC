from time import time

import autograd.numpy as np
from tqdm import tqdm

from pysmc.executor.sequential import SequentialExecutor
from pysmc.importance_sampling import estimate_moments_tempered
from pysmc.lkernel.asymptotic_lkernel import AsymptoticLKernel
from pysmc.recycling import NoRecycling
from pysmc.resampling.multinomial import MultinomialResampling
from pysmc.smc_sampler import mean_acceptance
from pysmc.tempering import LinearTempering
from pysmc.weight_updater import WeightUpdater


class TemperedSMCStatistics:
    """Per-iteration estimates and diagnostics of a tempered SMC run.

    ``acceptance_rate``, ``resampled`` and ``states`` follow the same conventions as in
    :class:`pysmc.smc_sampler.SMCStatistics`.
    """

    def __init__(self, N, K, dim, executor):
        self.N = N
        self.K = K
        self.dim = dim
        self.executor = executor
        self.mean_estimate = np.zeros([K, dim])
        self.recycled_mean_estimate = np.zeros([K, dim])
        self.variance_estimate = np.zeros([K, dim])
        self.recycled_variance_estimate = np.zeros([K, dim])
        self.log_normalising_constant = np.zeros(K)
        self.resampled = np.zeros(K, dtype=bool)
        self.ess = np.zeros(K)
        self.phi = np.zeros(K)
        self.recycling_constants = np.zeros(K)
        self.acceptance_rate = np.zeros(K)
        self.states = None
        self.run_time = None

    def update(self, k, smc_state):
        self.ess[k] = smc_state.ess
        self.phi[k] = smc_state.phi
        self.log_normalising_constant[k] = smc_state.log_normalising_constant
        self.acceptance_rate[k] = mean_acceptance(smc_state, self.executor)
        self.resampled[k] = smc_state.resampled


class TemperedSMCSampler:
    def __init__(
        self,
        target,
        forward_kernel,
        tempering=None,
        recycling=None,
        executor=None,
        rng=None,
        resampling_threshold=0.5,
    ):
        if tempering is None:
            tempering = LinearTempering()
        if recycling is None:
            recycling = NoRecycling()
        if executor is None:
            executor = SequentialExecutor()
        if rng is None:
            rng = np.random.default_rng()
        self.target = target  # Target distribution
        self.forward_kernel = forward_kernel  # Forward kernel distribution
        self.tempering = tempering  # Tempering scheme
        self.recycling = recycling  # Recycling scheme
        self.executor = executor  # Executor (Sequential, MPI)
        self.rng = rng

        self.resample_method = MultinomialResampling(
            resampling_threshold=resampling_threshold, executor=self.executor, rng=self.rng
        )
        self.lkernel = AsymptoticLKernel()
        self.weight_updater = WeightUpdater(
            self.target, self.forward_kernel, self.lkernel, self.executor
        )

    def sample(self, smc_state, smc_statistics, num_iters, record_states=False, verbose=False):
        """Run ``num_iters`` tempered iterations from ``smc_state``.

        Returns:
            The final state and the statistics. With ``record_states=True``, a copy of the
            state after each iteration is stored on ``smc_statistics.states``. The states are
            recorded either way, because the moment estimates use every iteration.
        """
        start_time = time()

        smc_states = []
        iterator = range(num_iters)
        iterator = (
            tqdm(iterator, desc="Sampling") if self.executor.rank == 0 and verbose else iterator
        )
        for k in iterator:
            smc_state.k = k + 1

            smc_state, smc_statistics = self.step(k, smc_statistics, smc_state)

            smc_states.append(smc_state.copy())

        smc_states, smc_statistics = estimate_moments_tempered(
            smc_states,
            smc_statistics,
            self.recycling,
            executor=self.executor,
            resampler=self.resample_method,
        )

        smc_statistics.run_time = time() - start_time
        if record_states:
            smc_statistics.states = smc_states

        return smc_states[-1], smc_statistics

    def step(self, k, smc_statistics, smc_state):
        # Update temperature: phi_old <- phi_{k-1}, phi <- phi_k
        smc_state = self.tempering.calculate_phi(smc_state)

        # Reweight the current particles from pi_{phi_{k-1}} to pi_{phi_k}
        smc_state = self.weight_updater.update(smc_state)

        # The move below targets pi_{phi_k}, so evaluate the particles at that temperature
        smc_state.log_pdfs = self.target.logpdf(smc_state.positions, phi=smc_state.phi)
        smc_state.log_pdf_grads = self.target.logpdfgrad(smc_state.positions, phi=smc_state.phi)

        # Resample if needed
        smc_state, _ = self.resample_method.resample_if_required(smc_state)

        # Move the particles with a pi_{phi_k}-invariant kernel
        smc_state = self.forward_kernel.propose(smc_state)

        # Estimate moments and diagnostics
        smc_statistics.update(k, smc_state)

        return smc_state, smc_statistics
