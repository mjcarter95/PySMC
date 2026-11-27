import autograd.numpy as np
from tqdm import tqdm

from pysmc.executor.sequential import SequentialExecutor
from pysmc.proposal.utils import count_divergent, draw_rows
from pysmc.recycling import NoRecycling
from pysmc.resampling.multinomial import MultinomialResampling
from pysmc.weight_updater import WeightUpdater

#: Ways the fixed-target warm-up sets the diagonal metric (see FixedTargetAdaptation).
METRIC_ADAPTATIONS = ("window", "iteration", "welford")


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
            epsilon = 1.0

            # Double the step size while the energy error is small, or halve it while it is
            # large, until the acceptance probability crosses 1/2.
            delta_H = self.CheckEpsilon(smc_state.positions[i], smc_state.log_pdf_grads[i], epsilon)
            direction = 1 if delta_H > np.log(0.5) else -1

            while True:
                delta_H = self.CheckEpsilon(
                    smc_state.positions[i], smc_state.log_pdf_grads[i], epsilon
                )

                if np.isnan(delta_H):
                    direction = -1
                    delta_H = -np.inf

                if direction == 1 and not delta_H > np.log(0.5):
                    break
                elif direction == -1 and not delta_H < np.log(0.5):
                    break
                else:
                    epsilon = 2.0 * epsilon if direction == 1 else 0.5 * epsilon

            step_size[i] = epsilon

        self.forward_kernel.set_step_size(step_size)

    def CheckEpsilon(self, x, grad_x, epsilon):
        """Energy change ``H(x', r') - H(x, r)`` of one leapfrog step from ``x``, as a float.

        ``x`` and ``grad_x`` are one particle's position and gradient, of shape ``(dim,)``.
        """
        dim = self.target.dim
        x = np.reshape(x, (dim,))

        # Sample a new momentum, of shape (dim,) even when dim == 1
        r = draw_rows(self.forward_kernel.momentum_proposal, 1, dim, self.rng)[0]

        # Take a leapfrog step with momentum r, using the proposal's integrator and metric
        _, r_prime, _, log_pdf_prime = self.forward_kernel.integrator.step(
            np.reshape(x, (1, dim)),
            np.reshape(r, (1, dim)),
            np.reshape(grad_x, (1, dim)),
            epsilon,
            phi=1.0,
        )
        r_prime = np.reshape(r_prime, (dim,))

        # Calculate the (log) Hamiltonians at the end and start of the proposal, with kinetic
        # energy (1/2) r^T M^-1 r
        inv_metric = self.forward_kernel.inv_metric
        H0 = self.target.logpdf(x, phi=1.0) - 0.5 * np.dot(r, np.multiply(inv_metric, r))
        # A step size too large overflows the step (NaN, handled by find_reasonable_epsilon)
        with np.errstate(over="ignore", invalid="ignore"):
            H1 = log_pdf_prime[0] - 0.5 * np.dot(r_prime, np.multiply(inv_metric, r_prime))
            delta_H = H1 - H0

        # The difference in the Hamiltonian, as a number whatever the target's dimension
        return float(np.squeeze(delta_H))

    def adapt(self, acceptance, Hbar, mu, k):
        """One dual-averaging update of each particle's step size, after the ``k``-th move.

        The ``k``-th update (from k = 0) is Stan's iteration m = k + 1: counting from 1 keeps the
        first update from setting the step size to exactly exp(mu).
        """
        m = k + 1
        eta = 1.0 / float(m + self.t0)
        Hbar = (1.0 - eta) * Hbar + eta * (self.delta - acceptance)

        self.forward_kernel.step_size = np.exp(mu - np.sqrt(m) / self.gamma * Hbar)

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


class IterationMetricAdaptation:
    """Diagonal metric set from the weighted particles at every warm-up iteration.

    Each iteration's weighted cloud gives a mean and variance per dimension, from the weights
    before resampling. With ``accumulate=True`` they are pooled over the iterations since the
    last :meth:`reset` (Welford/Chan's update for combining moments), each iteration counting
    with weight equal to its ESS, so an iteration whose weights have collapsed onto a few
    particles adds little. With ``accumulate=False`` only the current iteration is used.

    The estimate, with n effective samples behind it, is shrunk towards the current metric:
    (n * var + s * current) / (n + s), with ``shrinkage`` s. A cloud collapsed onto one point
    (n ~ 1, var = 0) therefore keeps most of the current metric instead of setting it to 0, and
    ``floor`` keeps every entry positive.

    The metric only changes between moves, so each move and its weight use one metric.
    """

    def __init__(self, forward_kernel, executor=None, accumulate=True, shrinkage=5.0, floor=1e-8):
        if executor is None:
            executor = SequentialExecutor()
        self.forward_kernel = forward_kernel
        self.executor = executor
        self.accumulate = accumulate
        self.shrinkage = float(shrinkage)
        self.floor = float(floor)
        self.reset()

    def reset(self):
        """Forget the pooled moments (at the start of each warm-up phase)."""
        self.n = 0.0
        self.mean = None
        self.m2 = None

    def adapt(self, smc_state):
        dim = smc_state.target.dim
        # Only particles with positive weight and a finite position count: a diverged particle
        # has weight 0 but an infinite position, and 0 * inf would make the moments NaN.
        positions = np.asarray(smc_state.positions, dtype=float)
        w = np.asarray(smc_state.normalised_weights, dtype=float)
        usable = (w > 0) & np.all(np.isfinite(positions), axis=1)
        w = np.where(usable, w, 0.0)
        total = self.executor.sum(np.sum(w))
        if not total > 0:
            return
        w = w / total
        positions = np.where(usable[:, np.newaxis], positions, 0.0)
        mean_k = self.executor.weighted_sum(positions, w)[:dim]
        var_k = self.executor.weighted_sum(np.square(positions - mean_k), w)[:dim]
        ess = float(1.0 / self.executor.sum(np.sum(np.square(w))))
        if not (np.all(np.isfinite(mean_k)) and np.all(np.isfinite(var_k))):
            return

        if not self.accumulate or self.mean is None:
            self.n, self.mean, self.m2 = ess, mean_k, ess * var_k
        else:
            n_new = self.n + ess
            delta = mean_k - self.mean
            self.mean = self.mean + delta * ess / n_new
            self.m2 = self.m2 + ess * var_k + np.square(delta) * self.n * ess / n_new
            self.n = n_new

        var = self.m2 / self.n
        current = np.asarray(self.forward_kernel.inv_metric, dtype=float)
        inv_metric = (self.n * var + self.shrinkage * current) / (self.n + self.shrinkage)
        self.forward_kernel.set_metric(np.maximum(inv_metric, self.floor))


class FixedTargetAdaptation:
    """Warm-up of the fixed-target adaptive sampler: tunes the step size and the diagonal metric.

    The particles target the posterior throughout (no tempering). Over five phases, each a
    window of SMC iterations, every particle's step size is tuned by dual averaging towards an
    acceptance statistic of 0.8, and between phases the diagonal metric is set to the particles'
    weighted variance. The sampling iterations then run with the weighted mean of the tuned step
    sizes.

    The proposal is HMC or NUTS, with or without an accept/reject step. Dual averaging targets
    the proposal's ``acceptance_statistic()``: min(1, exp(-dH)) of the trajectory for HMC, and
    the acceptance probability averaged over the trajectory for NUTS (Stan's ``accept_stat__``).
    Without an accept/reject step every move is taken, so the state's acceptance rate (always 1)
    can't be used.

    Args:
        target: Target distribution.
        forward_kernel: HMC or NUTS proposal to tune, in place.
        lkernel: L-kernel of the weight update.
        recycling: Recycling scheme. Defaults to none.
        executor: Executor to run on. Defaults to a single process.
        rng: Random number generator.
        resampling_threshold: Resample when the ESS falls below this fraction of the number of
            particles. Each particle's step-size adaptation state (step size, ``Hbar`` and
            ``mu``) moves with it when the particles are resampled.
        target_acceptance: Acceptance statistic dual averaging aims for. Defaults to 0.8.
        metric_adaptation: How the diagonal metric is set in phases 2-4 (phase 5 keeps it
            fixed). ``"iteration"`` (the default): the weighted particle variance at every
            iteration (:class:`IterationMetricAdaptation` with ``accumulate=False``).
            ``"welford"``: the same, pooled over the iterations of the phase with ESS weights
            (``accumulate=True``). ``"window"``: the weighted variance at the end of each
            phase only, the original scheme. Setting the metric at every iteration needed 1.2
            to 4.3 times fewer warm-up gradients than ``"window"`` for NUTS, at the same error.
        mu_factor: Dual averaging shrinks the log step size towards mu = log(mu_factor * e0),
            with e0 each particle's initial step size. Defaults to 10 for NUTS, as in Stan, and
            1 for HMC. Without an accept/reject step an HMC trajectory that is too long for its
            step size diverges and the particle gets zero weight; the pull towards 10 * e0 in the
            first iterations makes every particle diverge at once, and the population is lost.
            NUTS stops a diverging trajectory and keeps a finite point, so it tolerates it.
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
        target_acceptance=0.8,
        mu_factor=None,
        metric_adaptation="iteration",
    ):
        if metric_adaptation not in METRIC_ADAPTATIONS:
            raise ValueError(
                f"Invalid metric_adaptation {metric_adaptation!r}; available: "
                f"{', '.join(repr(m) for m in METRIC_ADAPTATIONS)}."
            )
        if not 0.0 < target_acceptance < 1.0:
            raise ValueError(f"target_acceptance must be in (0, 1), got {target_acceptance}.")
        if mu_factor is None:
            mu_factor = 1.0 if hasattr(forward_kernel, "num_steps") else 10.0
        if not mu_factor > 0:
            raise ValueError(f"mu_factor must be positive, got {mu_factor}.")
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
        self.step_size_adaption.delta = target_acceptance
        self.mu_factor = float(mu_factor)
        self.metric_adaptation = metric_adaptation
        self.iteration_metric = None
        if metric_adaptation != "window":
            self.iteration_metric = IterationMetricAdaptation(
                forward_kernel, executor, accumulate=metric_adaptation == "welford"
            )
        # Whether the current phase sets the metric at every iteration
        self._metric_every_iteration = False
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

        # Set adaption parameters
        Hbar = np.zeros(smc_state.num_particles_local)
        count = 0
        self.mu = np.log(self.mu_factor * self.forward_kernel.step_size)

        # Main adaption steps: phases 2-4 adapt the metric, phase 5 only the step size
        phases = [(0.5, 5, 30), (0.4, 3, 40), (0.2, 3, 40), (0.1, 3, 50)]
        for number, (tol, window, max_window) in enumerate(phases, start=2):
            start_phase(number)
            adapt_metric = number < 5
            self._metric_every_iteration = adapt_metric and self.iteration_metric is not None
            if self._metric_every_iteration:
                self.iteration_metric.reset()
            count, Hbar, smc_state = self.step(
                smc_state, adaption_statistics, count, Hbar, tol, window, max_window
            )
            if adapt_metric and self.iteration_metric is None:
                self.mass_matrix_adaption.adapt(smc_state)
            end_phase()
        self._metric_every_iteration = False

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

            # Adapt each particle's step size towards the target acceptance statistic
            Hbar = self.step_size_adaption.adapt(
                self.forward_kernel.acceptance_statistic(), Hbar, self.mu, count
            )

            # Update weights
            smc_state = self.weight_updater.update(smc_state)

            # Calculate recycling constant
            smc_state = self.recycling.calculate_constant(smc_state)

            # Estimate moments and diagnostics
            adaption_statistics.update(smc_state, num_divergent)

            # Set the metric from the weighted particles, before resampling
            if self._metric_every_iteration:
                self.iteration_metric.adapt(smc_state)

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
