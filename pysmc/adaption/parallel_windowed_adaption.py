import autograd.numpy as np
from tqdm import tqdm

from pysmc.executor.sequential import SequentialExecutor
from pysmc.recycling import NoRecycling
from pysmc.resampling.multinomial import MultinomialResampling
from pysmc.weight_updater import WeightUpdater


class StepSizeAdaption:
    def __init__(
        self,
        target,
        forward_kernel,
        lkernel,
        executor=None,
        rng=None,
    ):
        if executor is None:
            executor = SequentialExecutor()
        if rng is None:
            rng = np.random.default_rng()
        self.target = target
        self.forward_kernel = forward_kernel
        self.lkernel = lkernel
        self.executor = executor
        self.rng = rng

        # Adaption parameters
        self.t0 = 10
        self.gamma = 0.05
        self.delta = 0.8

    def find_reasonable_epsilon(self, smc_state):
        step_size = np.ones(smc_state.num_particles_local)

        for i in range(smc_state.num_particles_local):
            epsilon = 1

            delta_H = self.CheckEpsilon(smc_state.positions[i], smc_state.log_pdf_grads[i], epsilon)

            direction = np.where(delta_H > np.log(0.5), 1, -1)

            while True:
                delta_H = self.CheckEpsilon(
                    smc_state.positions[i], smc_state.log_pdf_grads[i], epsilon
                )

                if np.isnan(delta_H):
                    direction = -1
                    delta_H = -np.inf

                if np.all(direction == 1) and not np.any(delta_H > np.log(0.5)):
                    break
                elif np.all(direction == -1) and not np.any(delta_H < np.log(0.5)):
                    break
                else:
                    epsilon = np.where(direction == 1, 2.0 * epsilon, 0.5 * epsilon)

            step_size[i] = epsilon

        self.forward_kernel.set_step_size(step_size)

    def CheckEpsilon(self, x, grad_x, epsilon):
        # samples a new momentum
        r = self.forward_kernel.momentum_proposal.rvs(1, random_state=self.rng)

        # Take a leapfrog step with momentum r, using the proposal's metric
        x_prime, r_prime, _ = self.forward_kernel.NUTSLeapfrog(x, r, grad_x, 1, epsilon)

        # Calculate the (log) Hamiltonians at the end and start of the proposal, with kinetic
        # energy (1/2) r^T M^-1 r
        inv_metric = self.forward_kernel.inv_metric
        H0 = self.target.logpdf(x, phi=1.0) - 0.5 * np.dot(r, np.multiply(inv_metric, r))
        H1 = self.target.logpdf(x_prime, phi=1.0) - 0.5 * np.dot(
            r_prime, np.multiply(inv_metric, r_prime)
        )

        # calculate the difference in the Hamiltonian
        delta_H = H1 - H0

        return delta_H

    def adapt(self, acceptance, Hbar, mu, k):
        eta = 1.0 / float(k + self.t0)
        Hbar = (1.0 - eta) * Hbar + eta * (self.delta - acceptance)

        self.forward_kernel.step_size = np.exp(mu - np.sqrt(k) / self.gamma * Hbar)

        return Hbar


class MassMatrixAdaption:
    def __init__(
        self,
        target,
        forward_kernel,
        lkernel,
        executor=None,
        rng=None,
    ):
        if executor is None:
            executor = SequentialExecutor()
        if rng is None:
            rng = np.random.default_rng()
        self.target = target
        self.forward_kernel = forward_kernel
        self.lkernel = lkernel
        self.executor = executor
        self.rng = rng

    def adapt(self, smc_state):
        mean = self.executor.weighted_sum(smc_state.positions, smc_state.normalised_weights)
        var = self.executor.weighted_sum(
            np.square(smc_state.positions - mean), smc_state.normalised_weights
        )
        var = var[: smc_state.target.dim]

        # Inverse metric M^-1 = var; set_metric also sets the momentum distribution N(0, M)
        self.forward_kernel.set_metric(var)


class ParallelWindowedAdaption:
    """Warm-up of the adaptive sampler: tunes the per-particle step size and the diagonal metric.

    Args:
        resampling_threshold: Resample when the ESS falls below this fraction of the number of
            particles. Each particle's step-size adaptation state (step size, ``Hbar`` and
            ``mu``) moves with it when the particles are resampled.
    """

    def __init__(
        self,
        target,
        forward_kernel,
        lkernel,
        recycling=None,
        executor=None,
        rng=None,
        resampling_threshold=0.5,
    ):
        if recycling is None:
            recycling = NoRecycling()
        if executor is None:
            executor = SequentialExecutor()
        if rng is None:
            rng = np.random.default_rng()
        self.target = target
        self.forward_kernel = forward_kernel
        self.lkernel = lkernel
        self.recycling = recycling
        self.executor = executor
        self.rng = rng

        # Initialize the step size adaption and mass matrix adaption objects
        self.step_size_adaption = StepSizeAdaption(target, forward_kernel, lkernel, executor, rng)
        self.mass_matrix_adaption = MassMatrixAdaption(
            target, forward_kernel, lkernel, executor, rng
        )

        # Sampler components
        self.resample_method = MultinomialResampling(
            resampling_threshold=resampling_threshold, executor=self.executor, rng=self.rng
        )
        self.weight_updater = WeightUpdater(
            self.target, self.forward_kernel, self.lkernel, self.executor
        )

    def adapt(self, smc_state, adaption_statistics):
        # Initialize progress bar
        iterator = tqdm(total=5, desc="Warmup", leave=False) if self.executor.rank == 0 else None
        # with tqdm(total=5, desc="Warmup", leave=False) as pbar:
        iterator = range(5)
        iterator = tqdm(iterator, desc="Warmup") if self.executor.rank == 0 else iterator

        # Find reasonable initial step size
        if self.executor.rank == 0:
            iterator.set_description("Warmup Phase 1")
        self.step_size_adaption.find_reasonable_epsilon(smc_state)
        if self.executor.rank == 0:
            iterator.update(1)

        # Set adaption parameters
        Hbar = np.zeros(smc_state.num_particles_local)
        count = 0
        self.mu = np.log(10 * self.forward_kernel.step_size)

        # Main adaption steps
        if self.executor.rank == 0:
            iterator.set_description("Warmup Phase 2")
        count, Hbar, smc_state = self.step(smc_state, adaption_statistics, count, Hbar, 0.5, 5, 30)
        self.mass_matrix_adaption.adapt(smc_state)
        if self.executor.rank == 0:
            iterator.update(1)

        if self.executor.rank == 0:
            iterator.set_description("Warmup Phase 3")
        count, Hbar, smc_state = self.step(smc_state, adaption_statistics, count, Hbar, 0.4, 3, 40)
        self.mass_matrix_adaption.adapt(smc_state)
        if self.executor.rank == 0:
            iterator.update(1)

        if self.executor.rank == 0:
            iterator.set_description("Warmup Phase 4")
        count, Hbar, smc_state = self.step(smc_state, adaption_statistics, count, Hbar, 0.2, 3, 40)
        self.mass_matrix_adaption.adapt(smc_state)
        if self.executor.rank == 0:
            iterator.update(1)

        if self.executor.rank == 0:
            iterator.set_description("Warmup Phase 5")
        count, Hbar, smc_state = self.step(smc_state, adaption_statistics, count, Hbar, 0.1, 3, 50)
        if self.executor.rank == 0:
            iterator.update(1)

        # Set final step size
        final_step_size = np.ones(smc_state.num_particles_local) * self.executor.weighted_sum(
            self.forward_kernel.step_size, smc_state.normalised_weights
        )
        self.forward_kernel.set_step_size(final_step_size)

        return smc_state, self.forward_kernel, self.lkernel

    def step(self, smc_state, adaption_statistics, count, Hbar, Tol, WindowSize, MaxWindowRange):
        Step_converged = False
        Array_of_steps = []

        while_count = 1
        while not Step_converged and while_count < MaxWindowRange:
            # Move samples
            smc_state = self.forward_kernel.propose(smc_state)

            # Adapt samples
            Hbar = self.step_size_adaption.adapt(smc_state.acceptance_rate, Hbar, self.mu, count)

            # Update weights
            smc_state = self.weight_updater.update(smc_state)

            # Calculate recycling constant
            smc_state = self.recycling.calculate_constant(smc_state)

            # Estimate moments and diagnostics
            adaption_statistics.update(smc_state)

            # Resample if needed. Each particle's step size, Hbar and mu move with it.
            ess = smc_state.ess
            smc_state, (self.forward_kernel.step_size, Hbar, self.mu) = (
                self.resample_method.resample_if_required(
                    smc_state, self.forward_kernel.step_size, Hbar, self.mu
                )
            )

            Array_of_steps.append(
                self.executor.weighted_sum(
                    self.forward_kernel.step_size, smc_state.normalised_weights
                )
            )
            # print(Array_of_steps)
            if while_count > WindowSize - 1:
                if (
                    np.abs(
                        np.std(Array_of_steps[-WindowSize:]) / np.mean(Array_of_steps[-WindowSize:])
                    )
                    < Tol
                    and ess > smc_state.num_particles / 2
                ):
                    Step_converged = True

            while_count += 1
            count += 1

        return count, Hbar, smc_state
