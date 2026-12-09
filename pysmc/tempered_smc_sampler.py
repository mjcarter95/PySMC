import warnings
from time import time

import autograd.numpy as np
from tqdm import tqdm

from pysmc.adaption.tempering import move_cost
from pysmc.executor.sequential import SequentialExecutor
from pysmc.importance_sampling import estimate_moments_tempered
from pysmc.lkernel.asymptotic_lkernel import AsymptoticLKernel
from pysmc.postprocessing.distinct import num_distinct
from pysmc.postprocessing.pareto import pareto_khat_of_state
from pysmc.proposal.utils import count_divergent
from pysmc.recycling import NoRecycling
from pysmc.resampling.multinomial import MultinomialResampling
from pysmc.smc_sampler import mean_acceptance
from pysmc.tempering import LinearTempering
from pysmc.weight_updater import WeightUpdater


class TemperedSMCStatistics:
    """Per-iteration estimates and diagnostics of a tempered SMC run.

    ``acceptance_rate``, ``resampled``, ``pareto_k``, ``num_distinct`` and ``states`` follow the
    same conventions as in :class:`pysmc.smc_sampler.SMCStatistics`; ``acceptance_rate[k]`` is
    that of the last move of iteration k.

    ``num_moves[k]`` is the number of moves at iteration k, ``max_moves_hit[k]`` whether
    adaptive moves stopped at their cap, and ``num_evaluations[k]`` the target evaluations
    (gradient evaluations for HMC and NUTS) the moves used, over all processes. ``metric`` is
    the adapted metric (the HMC/NUTS inverse metric, or the RW step variance) at each iteration,
    shape (K, dim) in the target's unconstrained dimension, or None if the run adapts none.
    ``num_divergent[k]`` is the number of divergent moves at iteration k, over all of its moves
    and all processes (see ``SMCStatistics`` for how to read it). Pre-tuning's trial moves are
    not counted.

    With step-size tuning (pre-tuning), at each iteration k: ``trial_max[k]`` is the upper end of
    the trial range, ``fitted_step_size[k]`` the fitted eps* (or RW s*; NaN if the fit failed),
    ``max_num_steps[k]`` the HMC L_max after the update, ``step_size_mean[k]`` and
    ``step_size_sd[k]`` the weighted mean and SD of the chosen step sizes (or RW scales),
    ``num_steps_mean[k]`` the weighted mean of the chosen HMC numbers of steps,
    ``num_trial_evaluations[k]`` the target (gradient) evaluations of the trial moves, over all
    processes, and ``tuning_fallback[k]`` whether a fallback was used. With FT tuning,
    ``mean_score[k]`` is the weighted mean score of the moves iteration k's values were drawn
    from, and the trial and fit statistics stay NaN (FT makes no trial moves). They are NaN (0,
    False) without step-size tuning.
    """

    def __init__(self, N, K, dim, executor, pareto_k=False, distinct_particles=True):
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
        self.track_pareto_k = pareto_k
        self.pareto_k = np.full(K, np.nan)
        self.track_distinct = distinct_particles
        self.num_distinct = np.full(K, np.nan)
        self.num_moves = np.zeros(K, dtype=int)
        self.max_moves_hit = np.zeros(K, dtype=bool)
        self.num_evaluations = np.zeros(K, dtype=int)
        self.num_divergent = np.zeros(K, dtype=int)
        self.metric = None
        self.trial_max = np.full(K, np.nan)
        self.fitted_step_size = np.full(K, np.nan)
        self.max_num_steps = np.full(K, np.nan)
        self.step_size_mean = np.full(K, np.nan)
        self.step_size_sd = np.full(K, np.nan)
        self.num_steps_mean = np.full(K, np.nan)
        self.num_trial_evaluations = np.zeros(K, dtype=int)
        self.tuning_fallback = np.zeros(K, dtype=bool)
        self.mean_score = np.full(K, np.nan)
        self.states = None
        self.run_time = None

    def update(self, k, smc_state):
        self.ess[k] = smc_state.ess
        self.phi[k] = smc_state.phi
        self.log_normalising_constant[k] = smc_state.log_normalising_constant
        self.acceptance_rate[k] = mean_acceptance(smc_state, self.executor)
        self.resampled[k] = smc_state.resampled
        if self.track_pareto_k:
            self.pareto_k[k] = pareto_khat_of_state(smc_state, self.executor)
        if self.track_distinct:
            self.num_distinct[k] = num_distinct(smc_state.positions, self.executor)

    def update_moves(
        self, k, num_moves, num_evaluations, max_moves_hit=False, metric=None, num_divergent=0
    ):
        """Record iteration k's moves, and its adapted metric if there is one."""
        self.num_moves[k] = num_moves
        self.num_evaluations[k] = num_evaluations
        self.num_divergent[k] = num_divergent
        self.max_moves_hit[k] = max_moves_hit
        if metric is not None:
            if self.metric is None:
                self.metric = np.full((self.K, np.size(metric)), np.nan)
            self.metric[k] = metric

    def update_tuning(self, k, tuning):
        """Record iteration k's step-size tuning summary (see :class:`pysmc.adaption.PreTuning`)."""
        self.trial_max[k] = tuning["trial_max"]
        self.fitted_step_size[k] = tuning["fitted"]
        self.max_num_steps[k] = tuning["max_num_steps"]
        self.step_size_mean[k] = tuning["step_size_mean"]
        self.step_size_sd[k] = tuning["step_size_sd"]
        self.num_steps_mean[k] = tuning["num_steps_mean"]
        self.num_trial_evaluations[k] = tuning["num_trial_evaluations"]
        self.tuning_fallback[k] = tuning["fallback"]
        self.mean_score[k] = tuning.get("mean_score", np.nan)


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
        adaptation=None,
    ):
        """
        Args:
            adaptation: A :class:`pysmc.adaption.TemperingAdaptation` that sets the metric and
                runs the moves at each iteration, or None (the default) for one move with the
                kernel as given.
        """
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
        self.adaptation = adaptation  # Metric and number of moves, or None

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

        final_phi = smc_states[-1].phi if smc_states else smc_state.phi
        if final_phi < 1.0 and self.executor.rank == 0:
            warnings.warn(
                f"The tempered run ended at phi = {final_phi:.3g} after {num_iters} iterations, "
                "before reaching the target (phi = 1). The estimates are for a tempered target, "
                "not the posterior. Increase num_iters (adaptive tempering chooses its own "
                "steps, so it may need more iterations than expected).",
                UserWarning,
                stacklevel=2,
            )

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
        smc_state.log_pdf_grads = smc_state.log_pdf_grads_at(smc_state.positions)

        # Resample if needed
        smc_state, _ = self.resample_method.resample_if_required(smc_state)

        # Move the particles with a pi_{phi_k}-invariant kernel: once, or as the adaptation
        # decides, after it has set the metric from the particles
        if self.adaptation is None:
            smc_state = self.forward_kernel.propose(smc_state)
            cost = move_cost(self.forward_kernel, self.executor)
            divergent = count_divergent(self.forward_kernel, self.executor)
            moves = (1, cost, False, None, divergent)
        else:
            smc_state = self.adaptation.adapt(smc_state)
            smc_state = self.adaptation.move(smc_state)
            a = self.adaptation
            moves = (a.num_moves, a.num_evaluations, a.max_moves_hit, a.metric, a.num_divergent)

        # Estimate moments and diagnostics
        smc_statistics.update(k, smc_state)
        smc_statistics.update_moves(k, *moves)
        tuning = getattr(self.adaptation, "step_size_tuning", None)
        if tuning is not None and tuning.last is not None:
            smc_statistics.update_tuning(k, tuning.last)

        return smc_state, smc_statistics
