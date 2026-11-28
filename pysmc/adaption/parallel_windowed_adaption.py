import autograd.numpy as np
from tqdm import tqdm

from pysmc.executor.sequential import SequentialExecutor
from pysmc.proposal.utils import count_divergent, draw_rows
from pysmc.random import Site, as_particle_random
from pysmc.recycling import NoRecycling
from pysmc.resampling.systematic import SystematicResampling
from pysmc.state import ParticleAttribute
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
        self.target = target
        self.forward_kernel = forward_kernel
        self.lkernel = lkernel
        self.executor = executor
        self.rng = as_particle_random(rng)

        # Adaption parameters
        self.t0 = 10
        self.gamma = 0.05
        self.delta = 0.8

    def find_reasonable_epsilon(self, smc_state):
        """Set each particle's step size to a power of two at which one leapfrog step from it is
        accepted with probability about 1/2.

        Starting from 1, a particle's step size doubles while the energy error of a step is
        small, or halves while it is large, until the acceptance probability crosses 1/2. A step
        whose energy error is NaN (the step overflowed) counts as large. All the particles search
        together: each trial is one batched step for the particles still searching, with a fresh
        momentum keyed by the particle and the trial number.
        """
        n = smc_state.num_particles_local
        x, grad = smc_state.positions, smc_state.log_pdf_grads
        log_pdf = self.target.logpdf(x, phi=1.0)
        draws = self.rng.draws(smc_state.particle_ids)
        threshold = np.log(0.5)

        epsilon = np.ones(n)
        delta_H = self.energy_change(x, grad, log_pdf, epsilon, draws.at(step=0))
        direction = np.where(delta_H > threshold, 1, -1)
        searching = np.arange(n)
        trial = 0
        while searching.size:
            trial += 1
            delta_H = self.energy_change(
                x[searching],
                grad[searching],
                log_pdf[searching],
                epsilon[searching],
                draws[searching].at(step=trial),
            )
            overflowed = np.isnan(delta_H)
            direction[searching[overflowed]] = -1
            delta_H[overflowed] = -np.inf
            up = direction[searching] == 1
            done = np.where(up, ~(delta_H > threshold), ~(delta_H < threshold))
            searching = searching[~done]
            epsilon[searching] *= np.where(up[~done], 2.0, 0.5)

        self.forward_kernel.set_step_size(epsilon)

    def energy_change(self, x, grad_x, log_pdf, epsilon, draws):
        """Energy change ``H(x', r') - H(x, r)`` of one leapfrog step from each row of ``x``.

        ``x`` and ``grad_x`` have shape ``(n, dim)``, ``log_pdf`` and ``epsilon`` shape ``(n,)``.
        Each particle's momentum comes from ``draws``, bound to those particles.
        """
        dim = self.target.dim
        r = draw_rows(self.forward_kernel.momentum_proposal, draws, Site.WARMUP_MOMENTUM, dim)
        # Take a leapfrog step with momentum r, using the proposal's integrator and metric
        _, r_prime, _, log_pdf_prime = self.forward_kernel.integrator.step(
            np.reshape(x, (-1, dim)), r, np.reshape(grad_x, (-1, dim)), epsilon, phi=1.0
        )
        # Log Hamiltonians at the end and start of the step, with kinetic energy
        # (1/2) r^T M^-1 r. A step size too large overflows the step to NaN.
        inv_metric = self.forward_kernel.inv_metric
        H0 = log_pdf - 0.5 * np.sum(r * inv_metric * r, axis=-1)
        with np.errstate(over="ignore", invalid="ignore"):
            H1 = np.reshape(log_pdf_prime, (-1,)) - 0.5 * np.sum(
                r_prime * inv_metric * r_prime, axis=-1
            )
            return H1 - H0

    def CheckEpsilon(self, x, grad_x, epsilon, draws=None):
        """Energy change of one leapfrog step from one particle ``x``, as a float.

        ``x`` and ``grad_x`` have shape ``(dim,)``. The momentum comes from ``draws``, bound to
        that particle (by default, the next draw event for particle id 0).
        """
        dim = self.target.dim
        x = np.reshape(x, (1, dim))
        if draws is None:
            draws = self.rng.draws([0])
        log_pdf = np.reshape(self.target.logpdf(x, phi=1.0), (1,))
        delta_H = self.energy_change(x, grad_x, log_pdf, np.array([float(epsilon)]), draws)
        return float(delta_H[0])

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
        self.target = target
        self.forward_kernel = forward_kernel
        self.lkernel = lkernel
        self.executor = executor
        self.rng = as_particle_random(rng)

    def adapt(self, smc_state):
        mean = self.executor.weighted_sum(smc_state.positions, smc_state.normalised_weights)
        var = self.executor.weighted_sum(
            np.square(smc_state.positions - mean), smc_state.normalised_weights
        )
        var = var[: smc_state.target.dim]

        # Inverse metric M^-1 = var; set_metric also sets the momentum distribution N(0, M)
        self.forward_kernel.set_metric(var)


#: Per-particle attributes of the warm-up's dual-averaging step-size adaptation. They are
#: ``inherited``: set before each move and frozen during it, and moved with the particles.
STEP_SIZE = ParticleAttribute("step_size", kind="inherited")
DUAL_AVERAGING_HBAR = ParticleAttribute("dual_averaging_hbar", kind="inherited")
DUAL_AVERAGING_MU = ParticleAttribute("dual_averaging_mu", kind="inherited")


class ParallelWindowedAdaption:
    """Warm-up of the adaptive sampler: tunes the per-particle step size and the diagonal metric.

    Args:
        resampling_threshold: Resample when the ESS falls below this fraction of the number of
            particles. Each particle's step-size adaptation state (step size, ``Hbar`` and
            ``mu``) is held in the state's attributes ``step_size``, ``dual_averaging_hbar`` and
            ``dual_averaging_mu``, so it moves with the particle when they are resampled.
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
        self.target = target
        self.forward_kernel = forward_kernel
        self.lkernel = lkernel
        self.recycling = recycling
        self.executor = executor
        self.rng = as_particle_random(rng)

        # Initialize the step size adaption and mass matrix adaption objects
        self.step_size_adaption = StepSizeAdaption(
            target, forward_kernel, lkernel, executor, self.rng
        )
        self.mass_matrix_adaption = MassMatrixAdaption(
            target, forward_kernel, lkernel, executor, self.rng
        )

        # Sampler components
        self.resample_method = SystematicResampling(
            resampling_threshold=resampling_threshold, executor=self.executor, rng=self.rng
        )
        self.weight_updater = WeightUpdater(
            self.target, self.forward_kernel, self.lkernel, self.executor
        )

    def adapt(self, smc_state, adaption_statistics, verbose=False):
        """Run the five warm-up phases; show a progress bar on rank 0 if ``verbose``."""
        progress = tqdm(total=5, desc="Warmup") if verbose and self.executor.rank == 0 else None

        def start_phase(number):
            if progress is not None:
                progress.set_description(f"Warmup Phase {number}")

        def end_phase():
            if progress is not None:
                progress.update(1)

        # Find reasonable initial step size
        start_phase(1)
        self.step_size_adaption.find_reasonable_epsilon(smc_state)
        end_phase()

        # Set adaption parameters. They are per-particle attributes of the state, so resampling
        # moves them with their particles.
        Hbar = np.zeros(smc_state.num_particles_local)
        count = 0
        self.mu = np.log(10 * self.forward_kernel.step_size)
        smc_state.register(STEP_SIZE, self.forward_kernel.step_size)
        smc_state.register(DUAL_AVERAGING_HBAR, Hbar)
        smc_state.register(DUAL_AVERAGING_MU, self.mu)

        # Main adaption steps
        start_phase(2)
        count, Hbar, smc_state = self.step(smc_state, adaption_statistics, count, Hbar, 0.5, 5, 30)
        self.mass_matrix_adaption.adapt(smc_state)
        end_phase()

        start_phase(3)
        count, Hbar, smc_state = self.step(smc_state, adaption_statistics, count, Hbar, 0.4, 3, 40)
        self.mass_matrix_adaption.adapt(smc_state)
        end_phase()

        start_phase(4)
        count, Hbar, smc_state = self.step(smc_state, adaption_statistics, count, Hbar, 0.2, 3, 40)
        self.mass_matrix_adaption.adapt(smc_state)
        end_phase()

        start_phase(5)
        count, Hbar, smc_state = self.step(smc_state, adaption_statistics, count, Hbar, 0.1, 3, 50)
        end_phase()

        # Set final step size
        final_step_size = np.ones(smc_state.num_particles_local) * self.executor.weighted_sum(
            self.forward_kernel.step_size, smc_state.normalised_weights
        )
        self.forward_kernel.set_step_size(final_step_size)

        if progress is not None:
            progress.close()

        return smc_state, self.forward_kernel, self.lkernel

    def step(self, smc_state, adaption_statistics, count, Hbar, Tol, WindowSize, MaxWindowRange):
        Step_converged = False
        Array_of_steps = []

        while_count = 1
        while not Step_converged and while_count < MaxWindowRange:
            # Move samples
            smc_state = self.forward_kernel.propose(smc_state)
            num_divergent = count_divergent(self.forward_kernel, self.executor)

            # Adapt samples
            Hbar = self.step_size_adaption.adapt(smc_state.acceptance_rate, Hbar, self.mu, count)

            # Update weights
            smc_state = self.weight_updater.update(smc_state)

            # Calculate recycling constant
            smc_state = self.recycling.calculate_constant(smc_state)

            # Estimate moments and diagnostics
            adaption_statistics.update(smc_state, num_divergent)

            # Resample if needed. Each particle's step size, Hbar and mu are attributes of the
            # state, so they move with it.
            ess = smc_state.ess
            smc_state[STEP_SIZE.name] = self.forward_kernel.step_size
            smc_state[DUAL_AVERAGING_HBAR.name] = Hbar
            smc_state, _ = self.resample_method.resample_if_required(smc_state)
            self.forward_kernel.step_size = smc_state[STEP_SIZE.name]
            Hbar = smc_state[DUAL_AVERAGING_HBAR.name]
            self.mu = smc_state[DUAL_AVERAGING_MU.name]

            Array_of_steps.append(
                self.executor.weighted_sum(
                    self.forward_kernel.step_size, smc_state.normalised_weights
                )
            )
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
