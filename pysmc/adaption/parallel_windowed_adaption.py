import warnings

import autograd.numpy as np
from scipy.stats import multivariate_normal
from tqdm import tqdm

from pysmc.executor.sequential import SequentialExecutor
from pysmc.recycling import NoRecycling
from pysmc.resampling.multinomial import MultinomialResampling
from pysmc.state import SMCState
from pysmc.weight_updater import WeightUpdater

try:
    from smccomponents.resample.mpi.ncopies import check_stability, get_ncopies
    from smccomponents.resample.mpi.redistribution import fixed_size_redistribution

    smccomponents_available = True
except ImportError:
    warnings.warn(
        "SMCComponents is not installed. Resampling will occur centrally when sampling in "
        "parallel.\nVisit https://github.com/UoL-SignalProcessingGroup/SMCComponents for "
        "installation instructions",
        stacklevel=2,
    )
    smccomponents_available = False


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

    def Leapfrog(self, x, r, grad_x, step_size):
        """
        Description
        -----------
        Performs a single Leapfrog step returning the final position, momentum and gradient.
        """
        r = np.add(r, (step_size / 2) * grad_x)
        x = np.add(x, step_size * r)
        grad_x = self.target.logpdfgrad(x, phi=1.0)

        r = np.add(r, (step_size / 2) * grad_x)

        return x, r, grad_x

    def CheckEpsilon(self, x, grad_x, epsilon):
        # samples a new momentum
        r = self.forward_kernel.momentum_proposal.rvs(1, random_state=self.rng)

        # Take a leapfrog step with momentum r
        # x_prime, r_prime, _ = self.forward_kernel.NUTSLeapfrog(
        #     x, r, grad_x, 1.0, epsilon, print_text=False
        # )
        x_prime, r_prime, _ = self.Leapfrog(x, r, grad_x, epsilon)

        # Calculate the (log) Hamiltonians at the end and start of the proposal
        H0 = self.target.logpdf(x, phi=1.0) - (0.5 * np.dot(r, r))
        H1 = self.target.logpdf(x_prime, phi=1.0) - (0.5 * np.dot(r_prime, r_prime))

        # calculate the difference in the Hamiltonian
        delta_H = H1 - H0

        return delta_H

    def adapt(self, acceptance, Hbar, mu, k):
        eta = 1.0 / float(k + self.t0)
        Hbar = (1.0 - eta) * Hbar + eta * (self.delta - acceptance)

        self.forward_kernel.step_size = np.exp(mu - np.sqrt(k) / self.gamma * Hbar)

        return Hbar

    def resample_epsilon(self, smc_state, Hbar, mu):
        """TO DO: Resampling needs to be tidied up. The resampling module should be
        modified to redistribute several matrices / arrays at once.
        """

        if self.executor.num_procs == 1:
            i = np.linspace(0, smc_state.num_particles - 1, smc_state.num_particles, dtype=int)
            i_new = self.rng.choice(i, smc_state.num_particles, p=smc_state.normalised_weights)
            self.forward_kernel.step_size = self.forward_kernel.step_size[i_new]
            smc_state.positions = smc_state.positions[i_new]
            smc_state.momenta = smc_state.momenta[i_new]
            Hbar = Hbar[i_new]
            mu = mu[i_new]
        else:
            if smccomponents_available:
                # Resample all the particles
                n_copies = get_ncopies(
                    smc_state.normalised_weights,
                    smc_state.num_particles,
                    self.executor.comm,
                    self.rng,
                )
                n_copies = check_stability(
                    n_copies,
                    smc_state.num_particles,
                    smc_state.num_particles_local,
                    self.executor.comm,
                )

                # Reshape lists
                _epsilon = self.forward_kernel.step_size.reshape(smc_state.num_particles_local, 1)
                Hbar = Hbar.reshape(smc_state.num_particles_local, 1)
                mu = mu.reshape(smc_state.num_particles_local, 1)

                # Redistribute the resampled particles
                x_new = fixed_size_redistribution(smc_state.positions, n_copies)
                momenta = fixed_size_redistribution(smc_state.momenta, n_copies)
                _epsilon = fixed_size_redistribution(_epsilon, n_copies)
                Hbar = fixed_size_redistribution(Hbar, n_copies)
                mu = fixed_size_redistribution(mu, n_copies)

                # Update SMCState
                smc_state.positions = x_new
                smc_state.momenta = momenta
                self.forward_kernel.step_size = _epsilon.reshape(smc_state.num_particles_local)
                Hbar = Hbar.reshape(smc_state.num_particles_local)
                mu = mu.reshape(smc_state.num_particles_local)
            else:
                all_smc_state = SMCState(
                    target=smc_state.target,
                    num_particles=smc_state.num_particles,
                    executor=self.executor,
                )

                # Force all_smc_state to have correct shape
                all_smc_state.positions = np.empty((smc_state.num_particles, smc_state.target.dim))
                all_smc_state.normalised_weights = np.empty(smc_state.num_particles)
                all_smc_state.log_pdfs = np.empty(smc_state.num_particles)
                all_smc_state.log_pdf_grads = np.empty(
                    (smc_state.num_particles, smc_state.target.dim)
                )
                all_smc_state.momenta = np.empty((smc_state.num_particles, smc_state.target.dim))
                all_step_size = np.empty(smc_state.num_particles)
                all_Hbar = np.empty(smc_state.num_particles)
                all_mu = np.empty(smc_state.num_particles)

                # Gather particles and weights to the root process
                self.executor.comm.Gather(smc_state.positions, all_smc_state.positions, root=0)
                self.executor.comm.Gather(
                    smc_state.normalised_weights, all_smc_state.normalised_weights, root=0
                )
                self.executor.comm.Gather(smc_state.momenta, all_smc_state.momenta, root=0)
                self.executor.comm.Gather(self.forward_kernel.step_size, all_step_size, root=0)
                self.executor.comm.Gather(Hbar, all_Hbar, root=0)
                self.executor.comm.Gather(mu, all_mu, root=0)

                # Resample all the particles in the root process
                if self.executor.rank == 0:
                    i = np.linspace(
                        0, smc_state.num_particles - 1, smc_state.num_particles, dtype=int
                    )
                    i_new = self.rng.choice(
                        i, all_smc_state.num_particles, p=all_smc_state.normalised_weights
                    )
                    all_smc_state.positions = all_smc_state.positions[i_new]
                    all_smc_state.momenta = all_smc_state.momenta[i_new]
                    all_smc_state.normalised_weights = all_smc_state.normalised_weights[i_new]
                    all_step_size = all_step_size[i_new]
                    all_Hbar = all_Hbar[i_new]
                    all_mu = all_mu[i_new]

                # Redistributed the resampled particles
                self.executor.comm.Scatter(all_smc_state.positions, smc_state.positions)
                self.executor.comm.Scatter(all_smc_state.momenta, smc_state.momenta)
                self.executor.comm.Scatter(all_step_size, self.forward_kernel.step_size)
                self.executor.comm.Scatter(all_Hbar, Hbar)
                self.executor.comm.Scatter(all_mu, mu)

        smc_state.log_pdfs = smc_state.target.logpdf(smc_state.positions, phi=smc_state.phi)
        smc_state.log_pdf_grads = smc_state.target.logpdfgrad(
            smc_state.positions, phi=smc_state.phi
        )
        smc_state.log_weights = np.full(
            smc_state.num_particles_local,
            smc_state.log_normalising_constant - np.log(smc_state.num_particles),
        )
        smc_state.normalised_weights = np.exp(smc_state.log_weights)

        return smc_state, Hbar, mu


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

        metric = 1 / var  # set metric to 1/var

        # Set metric parameters where needed, i.e. in forwards proposal and for weight update eq.s
        self.forward_kernel.set_inv_metric(var)
        self.forward_kernel.momentum_proposal = multivariate_normal(
            mean=np.zeros(self.target.dim), cov=np.diag(metric)
        )


class ParallelWindowedAdaption:
    def __init__(
        self,
        target,
        forward_kernel,
        lkernel,
        recycling=None,
        executor=None,
        rng=None,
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
        self.resample_method = MultinomialResampling(executor=self.executor, rng=self.rng)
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

            # Resample if needed
            ess = smc_state.ess
            if ess < 0.5 * smc_state.num_particles:
                smc_state, Hbar, self.mu = self.step_size_adaption.resample_epsilon(
                    smc_state, Hbar, self.mu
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
