"""The top-level samplers: MCMCSampler, SMCSampler, AdaptiveSMCSampler and TemperedSMCSampler.

Each sampler is built from a target and named components, and shares the interface of
:class:`SamplerBase`: ``state, stats = sampler.run(num_samples, num_iters)``.
"""

from time import time
from typing import Any

import autograd.numpy as np
from numpy.random import Generator

from pysmc.adaption import FTTuning, ParallelWindowedAdaption, PreTuning, TemperingAdaptation
from pysmc.adaption.pretuning import proposal_kind
from pysmc.adaption.tempering import DEFAULT_MAX_MOVES
from pysmc.executor.sequential import SequentialExecutor
from pysmc.initialise import GaussianInitialiser, TemperedInitialiser, UniformInitialiser
from pysmc.lkernel import (
    AsymptoticLKernel,
    ForwardLKernel,
    GaussianApproxLKernel,
    GaussianApproxLOOLKernel,
    GaussianMixtureApproxLKernel,
    LKernelBase,
)
from pysmc.postprocessing.distinct import (
    DISTINCT_FRACTION_WARNING,
    check_distinct_threshold,
    warn_if_few_distinct,
)
from pysmc.proposal import (
    HMCProposal,
    NUTSProposal,
    ProposalBase,
    RWProposal,
    UnadjustedHMCProposal,
    UnadjustedNUTSProposal,
    UnadjustedRWProposal,
)
from pysmc.recycling import (
    BNCRecycling,
    CESSRecycling,
    ESSRecycling,
    NCRecycling,
    NoRecycling,
    RecyclingBase,
)
from pysmc.recycling.selection import create_iteration_selection
from pysmc.smc_sampler import SMCSampler as SMCS
from pysmc.smc_sampler import SMCStatistics
from pysmc.state import SMCState, check_num_particles
from pysmc.target import TargetBase
from pysmc.tempered_smc_sampler import TemperedSMCSampler as TemperedSMCS
from pysmc.tempered_smc_sampler import TemperedSMCStatistics
from pysmc.tempering import AdaptiveTempering, LinearTempering, TemperingBase


def set_seed(seed: int | None, executor=None) -> Generator:
    """Create the random number generator for a sampler on this process.

    With no seed, the generator draws fresh entropy from the OS, so every process and every run
    gets an independent stream.

    With a seed, a single process gets ``default_rng(seed)``. Under MPI, each rank gets the child
    stream ``SeedSequence(seed, spawn_key=(rank,))``. The run is then reproducible, but no two
    ranks draw the same numbers, so their particles are independent rather than duplicates.

    Args:
        seed: Seed for the run, or None for an unseeded run. Any non-negative integer is a
            valid seed, including 0.
        executor: Executor the sampler runs on. It gives the rank and number of processes.
            Defaults to a single process.

    Returns:
        Random number generator for this process.
    """
    if seed is None:
        return np.random.default_rng()

    if executor is None or executor.num_procs == 1:
        return np.random.default_rng(seed)

    return np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(executor.rank,)))


DEFAULT_PROPOSAL_ARGS: dict[str, dict[str, Any]] = {
    "rw": {"cov": 1.0},
    "hmc": {"step_size": 0.5, "num_steps": 5},
    "nuts": {"step_size": 0.5},
}


def create_proposal(
    proposal: str,
    target: TargetBase,
    proposal_args: dict[str, Any] | None,
    accept_reject: bool = False,
) -> ProposalBase:
    available_proposals = list(DEFAULT_PROPOSAL_ARGS)
    if proposal in DEFAULT_PROPOSAL_ARGS:
        # User-supplied arguments override the defaults for this proposal.
        proposal_args = {**DEFAULT_PROPOSAL_ARGS[proposal], **(proposal_args or {})}
    if proposal == "rw":
        if accept_reject:
            return RWProposal(target=target, **proposal_args)
        else:
            return UnadjustedRWProposal(target=target, **proposal_args)
    elif proposal == "hmc":
        cls = HMCProposal if accept_reject else UnadjustedHMCProposal
        return cls(target=target, **proposal_args)
    elif proposal == "nuts":
        cls = NUTSProposal if accept_reject else UnadjustedNUTSProposal
        return cls(target=target, **proposal_args)
    else:
        raise ValueError(
            f"Invalid proposal, available proposals are: {', '.join(available_proposals)}."
        )


def create_lkernel(
    lkernel: str,
    forward_kernel: ProposalBase,
    executor=None,
    rng=None,
) -> LKernelBase:
    """Create the L-kernel of a sampler whose moves have no accept/reject step.

    - ``"reverse_proposal"``: the forward proposal run backwards.
    - ``"gaussian_approximation"``: a Gaussian fitted to the joint sample, conditioned on the new
      position (:class:`~pysmc.lkernel.GaussianApproxLKernel`).
    - ``"gaussian_approximation_loo"``: the same, but each particle's density uses the fit to the
      other particles (:class:`~pysmc.lkernel.GaussianApproxLOOLKernel`).
    - ``"gaussian_mixture"``: a two-component Gaussian mixture fitted by EM at every iteration
      (:class:`~pysmc.lkernel.GaussianMixtureApproxLKernel`), seeded from ``rng``. Much slower.

    The asymptotic L-kernel is not offered here: it is only valid with pi-invariant
    (accept/reject) moves, so the samplers that use them, ``MCMCSampler`` and
    ``TemperedSMCSampler``, select it themselves.
    """
    if executor is None:
        executor = SequentialExecutor()
    available_lkernels = [
        "reverse_proposal",
        "gaussian_approximation",
        "gaussian_approximation_loo",
        "gaussian_mixture",
    ]
    if lkernel == "reverse_proposal":
        return ForwardLKernel(forward_kernel=forward_kernel)
    elif lkernel == "gaussian_approximation":
        return GaussianApproxLKernel(executor=executor)
    elif lkernel == "gaussian_approximation_loo":
        return GaussianApproxLOOLKernel(executor=executor)
    elif lkernel == "gaussian_mixture":
        return GaussianMixtureApproxLKernel(executor=executor, rng=rng)
    else:
        raise ValueError(
            f"Invalid L-kernel, available L-kernels are: {', '.join(available_lkernels)}."
        )


def create_recycling(
    recycling_scheme: str, executor=None, forward_kernel=None, iteration_selection: str = "all"
) -> RecyclingBase:
    """Create a recycling scheme. BNC also needs the sampler's ``forward_kernel``.

    ``iteration_selection`` is ``"all"`` to recycle every iteration, or ``"change_point"`` to
    drop the iterations before the recycling constants change level
    (:class:`~pysmc.recycling.ChangePointSelection`).
    """
    if executor is None:
        executor = SequentialExecutor()
    selection = create_iteration_selection(iteration_selection)
    available_recycling_schemes = ["none", "ess", "cess", "nc", "bnc"]
    if recycling_scheme == "none":
        return NoRecycling(executor=executor)
    elif recycling_scheme == "ess":
        return ESSRecycling(executor=executor, iteration_selection=selection)
    elif recycling_scheme == "cess":
        return CESSRecycling(executor=executor, iteration_selection=selection)
    elif recycling_scheme == "nc":
        return NCRecycling(executor=executor, iteration_selection=selection)
    elif recycling_scheme == "bnc":
        return BNCRecycling(forward_kernel, executor=executor, iteration_selection=selection)
    else:
        raise ValueError(
            "Invalid recycling scheme, available recycling schemes are: "
            f"{', '.join(available_recycling_schemes)}."
        )


def create_tempering(
    tempering_scheme: str, executor=None, tempering_args: dict[str, Any] | None = None
) -> TemperingBase:
    """Create a tempering scheme: ``"linear"`` or ``"adaptive"`` (ESS-based).

    ``tempering_args`` are keyword arguments of :class:`~pysmc.tempering.AdaptiveTempering`
    (``alpha``, ``solver``, ``measure``). Linear tempering has none.
    """
    if executor is None:
        executor = SequentialExecutor()
    available_tempering_schemes = ["linear", "adaptive"]
    if tempering_args and tempering_scheme != "adaptive":
        raise ValueError(
            f"tempering_args are options of adaptive tempering, which tempering scheme "
            f"{tempering_scheme!r} doesn't have."
        )
    if tempering_scheme == "linear":
        return LinearTempering(executor=executor)
    elif tempering_scheme == "adaptive":
        return AdaptiveTempering(executor=executor, **(tempering_args or {}))
    else:
        raise ValueError(
            "Invalid tempering scheme, available tempering schemes are: "
            f"{', '.join(available_tempering_schemes)}."
        )


Statistics = SMCStatistics | TemperedSMCStatistics

#: Values of ``TemperedSMCSampler``'s ``adaptation`` argument.
TEMPERING_ADAPTATIONS = (None, "metric", "pretuning", "ft")


def check_num_iters(num_iters) -> None:
    """Raise a ValueError unless ``num_iters`` is a positive integer."""
    if isinstance(num_iters, bool) or not isinstance(num_iters, (int, np.integer)) or num_iters < 1:
        raise ValueError(f"num_iters must be a positive integer, got {num_iters!r}.")


class SamplerBase:
    """The interface shared by the top-level samplers.

    A sampler is built from a target and its components, and :meth:`run` returns the final
    state and the statistics of the run. Every sampler exposes its components as attributes:

    Attributes:
        target: Target distribution.
        executor: Executor the sampler runs on.
        rng: Random number generator of this process, from :func:`set_seed`.
        initialiser: Draws the initial particles (see ``initial_distribution``).
        forward_kernel: Proposal that moves the particles.
        lkernel: L-kernel used in the weight update.
        recycling: Recycling scheme that combines the per-iteration estimates.
        engine: Low-level sampler that runs the iterations
            (:class:`pysmc.smc_sampler.SMCSampler` or
            :class:`pysmc.tempered_smc_sampler.TemperedSMCSampler`).
    """

    def __init__(self, target: TargetBase, executor=None, seed: int | None = None) -> None:
        if executor is None:
            executor = SequentialExecutor()
        self.target = target
        self.executor = executor
        self.rng = set_seed(seed, executor)

    @property
    def dim(self) -> int:
        """Dimension of the estimates: the constrained dimension for Stan models."""
        return getattr(self.target, "constrained_dim", self.target.dim)

    def run(
        self,
        num_samples: int,
        num_iters: int,
        record_states: bool = False,
        verbose: bool = False,
        *,
        pareto_k: bool = False,
        distinct_particles: bool = True,
        distinct_threshold: float = DISTINCT_FRACTION_WARNING,
    ) -> tuple[SMCState, Statistics]:
        """Run the sampler.

        Args:
            num_samples: Number of particles, across all processes. Under MPI it must be a
                power of two that divides evenly across the processes.
            num_iters: Number of iterations, at least 1.
            record_states: Whether to store a copy of the state after every iteration on
                ``stats.states``.
            verbose: Whether to show a progress bar.
            pareto_k: Whether to record the Pareto k-hat of the importance weights at every
                iteration on ``stats.pareto_k`` (see :mod:`pysmc.postprocessing.pareto`).
                Under MPI this gathers every particle's log weight at every iteration.
            distinct_particles: Whether to record the number of distinct particles at every
                iteration on ``stats.num_distinct``: copies left by resampling count once (see
                :mod:`pysmc.postprocessing.distinct`). Under MPI this gathers one 64-bit key
                per particle at every iteration.
            distinct_threshold: Warn if fewer than this fraction of the final particles are
                distinct (default 0.25). As with ``resampling_threshold``, 0 never warns and 1
                warns whenever any copies remain. Needs ``distinct_particles=True``.

        Returns:
            ``(state, stats)``: the final state and the statistics of the run. ``stats.states``
            is the list of per-iteration states if ``record_states`` is true, else None.
        """
        check_num_particles(num_samples, self.executor, name="num_samples")
        check_num_iters(num_iters)
        distinct_threshold = check_distinct_threshold(distinct_threshold)
        state, stats = self._run(
            num_samples, num_iters, record_states, verbose, pareto_k, distinct_particles
        )
        warn_if_few_distinct(stats, self.executor, distinct_threshold)
        return state, stats

    def _new_statistics(
        self, num_samples: int, num_iters: int, pareto_k: bool, distinct_particles: bool
    ) -> Statistics:
        return SMCStatistics(
            num_samples,
            self.dim,
            self.executor,
            pareto_k=pareto_k,
            distinct_particles=distinct_particles,
        )

    def _run(
        self,
        num_samples: int,
        num_iters: int,
        record_states: bool,
        verbose: bool,
        pareto_k: bool,
        distinct_particles: bool,
    ) -> tuple[SMCState, Statistics]:
        smc_statistics = self._new_statistics(num_samples, num_iters, pareto_k, distinct_particles)
        initial_state = self.initialiser.init(num_samples, num_iters)
        return self.engine.sample(initial_state, smc_statistics, num_iters, record_states, verbose)


class MCMCSampler(SamplerBase):
    """Independent MCMC chains, one per particle, run as an SMC sampler with fixed weights.

    The proposal has an accept/reject step, so each move leaves the target invariant, and the
    asymptotic L-kernel keeps the weights equal. By default the chains never resample, and the
    normalising-constant estimate is not meaningful.

    Args:
        target: Target distribution.
        proposal: ``"rw"``, ``"hmc"`` or ``"nuts"``, each with accept/reject.
        proposal_args: Arguments for the proposal, merged over ``DEFAULT_PROPOSAL_ARGS``:

            - ``"rw"``: ``cov``, the variance of the Gaussian step in every dimension, and
              ``scale``, a factor on the step's standard deviation (default 1).
            - ``"hmc"``: ``step_size`` and ``num_steps`` (each a scalar, or one value per
              particle on this process), ``inv_metric`` (diagonal of M^-1), and
              ``step_size_jitter`` and ``num_steps_jitter`` (fractions in [0, 1) by which to
              jitter them at every move; default 0), and ``divergence_threshold``, the energy
              error above which a move counts as divergent (default 1000).
            - ``"nuts"``: ``step_size``, ``inv_metric``, ``selection`` (``"slice"``, the
              default, or ``"multinomial"``: the pi-invariant NUTS moves), ``max_tree_depth``
              and ``step_size_jitter``.

            See :class:`~pysmc.proposal.UnadjustedHMCProposal`,
            :class:`~pysmc.proposal.UnadjustedNUTSProposal` and
            :class:`~pysmc.proposal.NUTSProposal` for the details.
        executor: Executor to run on. Defaults to a single process.
        seed: Seed for the run (see :func:`set_seed`).
        initial_distribution: Where the chains start: any object with ``rvs(size,
            random_state)``. Defaults to U(0, 1) in every dimension.
        resampling_threshold: 0 (the default) never resamples. The weights stay equal, so the
            ESS is always N, and the only other setting that changes anything is 1, which
            resamples before every move: each chain then continues from a chain drawn
            uniformly at random, so the chains are no longer independent.
    """

    def __init__(
        self,
        target: TargetBase,
        proposal: str = "rw",
        proposal_args: dict[str, Any] | None = None,
        executor=None,
        seed: int | None = None,
        *,
        initial_distribution=None,
        resampling_threshold: float = 0.0,
    ) -> None:
        super().__init__(target, executor, seed)
        proposal_args = {**(proposal_args or {}), "rng": self.rng}

        self.forward_kernel = create_proposal(proposal, target, proposal_args, accept_reject=True)
        self.lkernel = AsymptoticLKernel()
        self.recycling = NoRecycling(executor=self.executor)
        self.initialiser = UniformInitialiser(
            target,
            initial_distribution,
            executor=self.executor,
            rng=self.rng,
            gradients=self.forward_kernel.uses_gradients,
        )
        self.engine = SMCS(
            target=target,
            forward_kernel=self.forward_kernel,
            lkernel=self.lkernel,
            recycling=self.recycling,
            executor=self.executor,
            rng=self.rng,
            resampling_threshold=resampling_threshold,
        )


class SMCSampler(SamplerBase):
    """SMC sampler for a fixed target, with moves that have no accept/reject step.

    Args:
        target: Target distribution.
        proposal: ``"rw"``, ``"hmc"`` or ``"nuts"``, without accept/reject.
        proposal_args: Arguments for the proposal, merged over ``DEFAULT_PROPOSAL_ARGS``:

            - ``"rw"``: ``cov``, the variance of the Gaussian step in every dimension, and
              ``scale``, a factor on the step's standard deviation (default 1).
            - ``"hmc"``: ``step_size`` and ``num_steps`` (each a scalar, or one value per
              particle on this process), ``inv_metric`` (diagonal of M^-1), and
              ``step_size_jitter`` and ``num_steps_jitter`` (fractions in [0, 1) by which to
              jitter them at every move; default 0), and ``divergence_threshold``, the energy
              error above which a move counts as divergent (default 1000).
            - ``"nuts"``: ``step_size``, ``inv_metric``, ``selection``, ``max_tree_depth``
              and ``step_size_jitter``. ``selection`` is ``"uniform"`` by default: unadjusted
              NUTS, which returns a point uniformly from the trajectory, so the L-kernel
              weight is exact, as for unadjusted HMC. ``"slice"`` and ``"multinomial"``
              select by energy, so with an L-kernel the weight counts the energy change twice
              and the estimates are biased; they are for comparison only.

            See :class:`~pysmc.proposal.UnadjustedHMCProposal` and
            :class:`~pysmc.proposal.UnadjustedNUTSProposal` for the details.
        lkernel: ``"reverse_proposal"``, ``"gaussian_approximation"``,
            ``"gaussian_approximation_loo"`` or ``"gaussian_mixture"`` (see
            :func:`create_lkernel`).
        recycling_scheme: ``"none"``, ``"ess"``, ``"cess"``, ``"nc"`` or ``"bnc"``
            (random walk only).
        iteration_selection: ``"all"`` or ``"change_point"``: which iterations the recycling
            scheme combines (see :func:`create_recycling`).
        executor: Executor to run on. Defaults to a single process.
        seed: Seed for the run (see :func:`set_seed`).
        initial_distribution: Distribution the initial particles are drawn from and
            importance-weighted against: any object with ``rvs(size, random_state)`` and
            ``logpdf(x)``, such as a frozen SciPy distribution. Defaults to N(0, I).
        resampling_threshold: Resample when the ESS falls below this fraction of
            ``num_samples`` (default 0.5). 0 never resamples, and 1 resamples at every iteration.
    """

    def __init__(
        self,
        target: TargetBase,
        proposal: str = "rw",
        proposal_args: dict[str, Any] | None = None,
        lkernel: str = "reverse_proposal",
        recycling_scheme: str = "none",
        executor=None,
        seed: int | None = None,
        *,
        initial_distribution=None,
        resampling_threshold: float = 0.5,
        iteration_selection: str = "all",
    ) -> None:
        super().__init__(target, executor, seed)
        proposal_args = {**(proposal_args or {}), "rng": self.rng}

        self.forward_kernel = create_proposal(proposal, target, proposal_args)
        self.lkernel = create_lkernel(lkernel, self.forward_kernel, self.executor, self.rng)
        self.recycling = create_recycling(
            recycling_scheme, self.executor, self.forward_kernel, iteration_selection
        )
        self.initialiser = GaussianInitialiser(
            target,
            initial_distribution,
            executor=self.executor,
            rng=self.rng,
            gradients=self.forward_kernel.uses_gradients,
        )
        self.engine = SMCS(
            target=target,
            forward_kernel=self.forward_kernel,
            lkernel=self.lkernel,
            recycling=self.recycling,
            executor=self.executor,
            rng=self.rng,
            resampling_threshold=resampling_threshold,
        )


class AdaptiveSMCSampler(SamplerBase):
    """SMC sampler with NUTS moves whose step size and metric are tuned during a warm-up.

    The proposal is fixed: unadjusted NUTS (uniform selection over the trajectory, see
    :class:`~pysmc.proposal.UnadjustedNUTSProposal`), weighted with an L-kernel. The warm-up
    uses NUTS's own leapfrog integrator to find an initial step size, then tunes the
    per-particle step size and the diagonal metric over several windows, before the
    ``num_iters`` sampling iterations run with the tuned values. The warm-up's iteration count
    is ``stats.adaption_K``, and its time ``stats.adaption_time``.

    Args:
        target: Target distribution.
        lkernel: ``"reverse_proposal"``, ``"gaussian_approximation"``,
            ``"gaussian_approximation_loo"`` or ``"gaussian_mixture"`` (see
            :func:`create_lkernel`).
        recycling_scheme: ``"none"``, ``"ess"``, ``"cess"`` or ``"nc"``.
        iteration_selection: ``"all"`` or ``"change_point"``: which iterations the recycling
            scheme combines (see :func:`create_recycling`).
        executor: Executor to run on. Defaults to a single process.
        seed: Seed for the run (see :func:`set_seed`).
        initial_distribution: As for :class:`SMCSampler`. Defaults to N(0, I).
        resampling_threshold: Resample when the ESS falls below this fraction of
            ``num_samples`` (default 0.5), in the warm-up and in the sampling iterations.
            0 never resamples, and 1 resamples at every iteration.
    """

    def __init__(
        self,
        target: TargetBase,
        lkernel: str = "reverse_proposal",
        recycling_scheme: str = "none",
        executor=None,
        seed: int | None = None,
        *,
        initial_distribution=None,
        resampling_threshold: float = 0.5,
        iteration_selection: str = "all",
    ) -> None:
        super().__init__(target, executor, seed)

        # The warm-up overwrites the default step size before it is used.
        self.forward_kernel = create_proposal("nuts", target, {"rng": self.rng})
        self.lkernel = create_lkernel(lkernel, self.forward_kernel, self.executor, self.rng)
        self.recycling = create_recycling(
            recycling_scheme, self.executor, self.forward_kernel, iteration_selection
        )
        self.initialiser = GaussianInitialiser(
            target,
            initial_distribution,
            executor=self.executor,
            rng=self.rng,
            gradients=self.forward_kernel.uses_gradients,
        )
        self.adaption = ParallelWindowedAdaption(
            target,
            self.forward_kernel,
            self.lkernel,
            self.recycling,
            self.executor,
            self.rng,
            resampling_threshold=resampling_threshold,
        )
        self.engine = SMCS(
            target=target,
            forward_kernel=self.forward_kernel,
            lkernel=self.lkernel,
            recycling=self.recycling,
            executor=self.executor,
            rng=self.rng,
            resampling_threshold=resampling_threshold,
        )

    def _run(
        self,
        num_samples: int,
        num_iters: int,
        record_states: bool,
        verbose: bool,
        pareto_k: bool,
        distinct_particles: bool,
    ) -> tuple[SMCState, SMCStatistics]:
        smc_statistics = self._new_statistics(num_samples, num_iters, pareto_k, distinct_particles)
        initial_state = self.initialiser.init(num_samples, num_iters)

        # Tune the step size and metric of the forward kernel in place
        start_time = time()
        smc_state, _, _ = self.adaption.adapt(initial_state, smc_statistics, verbose)
        smc_statistics.adaption_time = time() - start_time
        smc_statistics.adaption_K = smc_statistics.K

        smc_state, smc_statistics = self.engine.sample(
            smc_state, smc_statistics, num_iters, record_states, verbose
        )
        smc_statistics.total_run_time = smc_statistics.adaption_time + smc_statistics.run_time

        return smc_state, smc_statistics


class TemperedSMCSampler(SamplerBase):
    """SMC sampler that tempers from the prior (phi = 0) to the target (phi = 1).

    The moves have an accept/reject step, so each leaves its tempered target invariant, and the
    asymptotic L-kernel reweights the particles between temperatures. The target's ``logpdf``
    must take ``phi`` and be log prior + phi * log likelihood.

    Args:
        target: Target distribution.
        proposal: ``"rw"``, ``"hmc"`` or ``"nuts"``, each with accept/reject.
        proposal_args: Arguments for the proposal, merged over ``DEFAULT_PROPOSAL_ARGS``:

            - ``"rw"``: ``cov``, the variance of the Gaussian step in every dimension, and
              ``scale``, a factor on the step's standard deviation (default 1).
            - ``"hmc"``: ``step_size`` and ``num_steps`` (each a scalar, or one value per
              particle on this process), ``inv_metric`` (diagonal of M^-1), and
              ``step_size_jitter`` and ``num_steps_jitter`` (fractions in [0, 1) by which to
              jitter them at every move; default 0), and ``divergence_threshold``, the energy
              error above which a move counts as divergent (default 1000).
            - ``"nuts"``: ``step_size``, ``inv_metric``, ``selection`` (``"slice"``, the
              default, or ``"multinomial"``: the pi-invariant NUTS moves), ``max_tree_depth``
              and ``step_size_jitter``.

            See :class:`~pysmc.proposal.UnadjustedHMCProposal`,
            :class:`~pysmc.proposal.UnadjustedNUTSProposal` and
            :class:`~pysmc.proposal.NUTSProposal` for the details.
        tempering_scheme: ``"linear"`` or ``"adaptive"``.
        recycling_scheme: ``"none"``, ``"ess"``, ``"cess"`` or ``"nc"``.
        iteration_selection: ``"all"`` or ``"change_point"``: which iterations the recycling
            scheme combines (see :func:`create_recycling`).
        executor: Executor to run on. Defaults to a single process.
        seed: Seed for the run (see :func:`set_seed`).
        initial_distribution: Distribution the initial particles are drawn from and
            importance-weighted against, towards the first tempered target. Any object with
            ``rvs(size, random_state)`` and ``logpdf(x)``. Defaults to N(0, I); pass the prior
            when it is much wider than N(0, I), or the initial weights degenerate.
        resampling_threshold: Resample when the ESS falls below this fraction of
            ``num_samples`` (default 0.5). 0 never resamples, and 1 resamples at every
            temperature.
        adaptation: None (the default) to move with the proposal as given, or ``"metric"``
            to set its metric from the particles at every temperature, before the move: the
            HMC/NUTS inverse metric, or the RW step variance, becomes the weighted variance of
            the particles, regularised towards a small constant (see
            :class:`pysmc.adaption.TemperingAdaptation`). The ``inv_metric`` or ``cov`` in
            ``proposal_args`` is then not used. For RW the step is N(0, s^2 Sigma), with
            ``scale`` s defaulting to 2.38 / sqrt(dim), the standard random-walk scaling for
            Gaussian targets (Roberts, Gelman & Gilks, 1997).

            ``"pretuning"`` also adapts the metric, then chooses each particle's step size (and
            HMC number of steps, or RW scale) before every move from one trial move per particle
            (Algorithm 6; see :class:`pysmc.adaption.PreTuning`). ``"ft"`` also adapts the
            metric, and gives each particle its own step size (and HMC number of steps, or RW
            scale), resampled at every temperature in proportion to how far the previous
            temperature's first move went per unit cost, then perturbed (Algorithm 5; see
            :class:`pysmc.adaption.FTTuning`). With either, the ``step_size``, ``num_steps`` and
            ``scale`` in ``proposal_args`` are not used.
        moves: Moves per temperature: a positive integer (default 1), or ``"adaptive"`` to
            repeat the move until the particles have decorrelated from their positions before
            the first move (Algorithm 3 of Buchholz, Chopin & Jacob).
        max_moves: Cap on the number of adaptive moves per temperature. Defaults to 1000 for
            RW and 100 for HMC and NUTS, the values of the authors' code.
        decorrelation_threshold: With adaptive moves, the threshold on each dimension's
            product of correlations (default 0.1).
        decorrelation_fraction: With adaptive moves, the fraction of the dimensions allowed to
            stay above the threshold when the moves stop (default 0.1).
        adaptation_args: Options of the step-size scheme. For ``adaptation="ft"``, the keyword
            arguments of :class:`pysmc.adaption.FTTuning` (``initial_max``,
            ``initial_num_steps``, ``step_size_sd``, ``min_num_steps``, ``max_num_steps``). For
            ``adaptation="pretuning"``, those of :class:`pysmc.adaption.PreTuning`
            (``target_acceptance``,
            ``initial_trial_max``, ``max_num_steps``, ``num_steps_change``, ``raise_fraction``,
            ``lower_fraction``, ``log_ratio_clip``, and for NUTS ``trial_max_tree_depth``).
        tempering_args: Options of adaptive tempering, the keyword arguments of
            :class:`pysmc.tempering.AdaptiveTempering`: ``alpha``, the target ESS as a fraction
            of ``num_samples`` (default 0.5); ``solver``, ``"bisect"`` (the default) or
            ``"brentq"``, which needs about a quarter of the ESS evaluations; and ``measure``,
            ``"ess"`` (the default) or ``"cess"``, the conditional ESS, which accounts for the
            current weights (use it only with resampling).

    The adaptation follows Buchholz, A., Chopin, N. and Jacob, P. E., "Adaptive tuning of
    Hamiltonian Monte Carlo within sequential Monte Carlo", arXiv:1808.07730 (v2, 2020).

    Attributes:
        tempering: Tempering scheme, in addition to the :class:`SamplerBase` attributes.
        adaptation: The :class:`pysmc.adaption.TemperingAdaptation` that sets the metric and
            runs the moves, or None for one move with the proposal as given.
    """

    def __init__(
        self,
        target: TargetBase,
        proposal: str = "rw",
        proposal_args: dict[str, Any] | None = None,
        tempering_scheme: str = "linear",
        recycling_scheme: str = "none",
        executor=None,
        seed: int | None = None,
        *,
        initial_distribution=None,
        resampling_threshold: float = 0.5,
        iteration_selection: str = "all",
        adaptation: str | None = None,
        moves: int | str = 1,
        max_moves: int | None = None,
        decorrelation_threshold: float = 0.1,
        decorrelation_fraction: float = 0.1,
        adaptation_args: dict[str, Any] | None = None,
        tempering_args: dict[str, Any] | None = None,
    ) -> None:
        if adaptation not in TEMPERING_ADAPTATIONS:
            raise ValueError(
                f"Invalid adaptation {adaptation!r}; available: "
                f"{', '.join(repr(a) for a in TEMPERING_ADAPTATIONS)}."
            )
        if adaptation_args and adaptation not in ("pretuning", "ft"):
            raise ValueError(
                f"adaptation_args are options of a step-size scheme, which adaptation "
                f"{adaptation!r} doesn't have."
            )
        # BNC estimates each iteration's constant from the density of the move, which the
        # tempered sampler's accept/reject kernels do not have.
        if recycling_scheme == "bnc":
            raise ValueError(
                "BNC recycling is not available for the tempered SMC sampler, whose accept/reject "
                "moves have no proposal density. Use 'nc', 'ess' or 'cess' instead."
            )
        super().__init__(target, executor, seed)
        user_args = proposal_args or {}
        proposal_args = {**user_args, "rng": self.rng}
        if adaptation is not None and proposal == "rw" and "scale" not in user_args:
            proposal_args["scale"] = 2.38 / np.sqrt(target.dim)

        self.forward_kernel = create_proposal(proposal, target, proposal_args, accept_reject=True)
        self.adaptation = None
        step_size_tuning = None
        if adaptation in ("pretuning", "ft"):
            tuning_cls = PreTuning if adaptation == "pretuning" else FTTuning
            step_size_tuning = tuning_cls(
                proposal_kind(self.forward_kernel),
                target.dim,
                self.executor,
                self.rng,
                **(adaptation_args or {}),
            )
        if adaptation is not None or moves != 1:
            self.adaptation = TemperingAdaptation(
                self.forward_kernel,
                self.executor,
                adapt_metric=adaptation is not None,
                moves=moves,
                max_moves=DEFAULT_MAX_MOVES.get(proposal, 100) if max_moves is None else max_moves,
                decorrelation_threshold=decorrelation_threshold,
                decorrelation_fraction=decorrelation_fraction,
                step_size_tuning=step_size_tuning,
            )
        self.tempering = create_tempering(tempering_scheme, self.executor, tempering_args)
        self.recycling = create_recycling(
            recycling_scheme, self.executor, iteration_selection=iteration_selection
        )
        self.initialiser = TemperedInitialiser(
            target,
            initial_distribution,
            executor=self.executor,
            rng=self.rng,
            tempering=self.tempering,
            gradients=self.forward_kernel.uses_gradients,
        )
        self.engine = TemperedSMCS(
            target=target,
            forward_kernel=self.forward_kernel,
            tempering=self.tempering,
            recycling=self.recycling,
            executor=self.executor,
            rng=self.rng,
            resampling_threshold=resampling_threshold,
            adaptation=self.adaptation,
        )
        self.lkernel = self.engine.lkernel

    def _new_statistics(
        self, num_samples: int, num_iters: int, pareto_k: bool, distinct_particles: bool
    ) -> TemperedSMCStatistics:
        return TemperedSMCStatistics(
            num_samples,
            num_iters,
            self.dim,
            self.executor,
            pareto_k=pareto_k,
            distinct_particles=distinct_particles,
        )
