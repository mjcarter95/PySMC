from abc import ABC, abstractmethod
from time import time
from typing import Any

import autograd.numpy as np
from numpy.random import Generator

from pysmc.adaption import ParallelWindowedAdaption
from pysmc.executor.sequential import SequentialExecutor
from pysmc.initialise import (
    GaussianInitialiser,
    InitialiserBase,
    TemperedInitialiser,
    UniformInitialiser,
)
from pysmc.lkernel import AsymptoticLKernel, ForwardLKernel, GaussianApproxLKernel, LKernelBase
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
from pysmc.smc_sampler import SMCSampler as SMCS
from pysmc.smc_sampler import SMCStatistics
from pysmc.state import SMCState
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
) -> LKernelBase:
    if executor is None:
        executor = SequentialExecutor()
    available_lkernels = ["reverse_proposal", "gaussian_approximation"]
    if lkernel == "reverse_proposal":
        return ForwardLKernel(forward_kernel=forward_kernel)
    elif lkernel == "gaussian_approximation":
        return GaussianApproxLKernel(executor=executor)
    else:
        raise ValueError(
            f"Invalid L-kernel, available L-kernels are: {', '.join(available_lkernels)}."
        )


def create_recycling(recycling_scheme: str, executor=None, forward_kernel=None) -> RecyclingBase:
    """Create a recycling scheme. BNC also needs the sampler's ``forward_kernel``."""
    if executor is None:
        executor = SequentialExecutor()
    available_recycling_schemes = ["none", "ess", "cess", "nc", "bnc"]
    if recycling_scheme == "none":
        return NoRecycling(executor=executor)
    elif recycling_scheme == "ess":
        return ESSRecycling(executor=executor)
    elif recycling_scheme == "cess":
        return CESSRecycling(executor=executor)
    elif recycling_scheme == "nc":
        return NCRecycling(executor=executor)
    elif recycling_scheme == "bnc":
        return BNCRecycling(forward_kernel, executor=executor)
    else:
        raise ValueError(
            "Invalid recycling scheme, available recycling schemes are: "
            f"{', '.join(available_recycling_schemes)}."
        )


def create_tempering(tempering_scheme: str) -> TemperingBase:
    available_tempering_schemes = ["linear", "adaptive"]
    if tempering_scheme == "linear":
        return LinearTempering()
    elif tempering_scheme == "adaptive":
        return AdaptiveTempering()
    else:
        raise ValueError(
            "Invalid tempering scheme, available tempering schemes are: "
            f"{', '.join(available_tempering_schemes)}."
        )


class BaseAPI(ABC):
    def __init__(
        self,
        initialiser: type[InitialiserBase],
        sampler: type[SMCS],
        initialiser_args: dict[str, Any] | None = None,
        sampler_args: dict[str, Any] | None = None,
    ) -> None:
        self.initialiser = initialiser
        self.initialiser_args = initialiser_args
        self.sampler = sampler
        self.sampler_args = sampler_args

    @abstractmethod
    def run(self, num_samples: int, num_iters: int, verbose: bool = False):
        pass


class SamplerAPI(BaseAPI):
    def __init__(
        self,
        initialiser: type[InitialiserBase],
        sampler: type[SMCS],
        initialiser_args: dict[str, Any] | None = None,
        sampler_args: dict[str, Any] | None = None,
    ) -> None:
        self.initialiser = initialiser(**initialiser_args)
        self.sampler = sampler(**sampler_args)

    def run(
        self,
        num_samples: int,
        num_iters: int,
        smc_statistics: SMCStatistics,
        record_states: bool = False,
        verbose: bool = False,
    ) -> tuple[SMCState, SMCStatistics] | list[SMCState]:
        initial_state = self.initialiser.init(num_samples)
        initial_state.num_iters = num_iters
        final_state = self.sampler.sample(
            initial_state, smc_statistics, num_iters, record_states, verbose
        )

        return final_state


class MCMCSampler(BaseAPI):
    def __init__(
        self,
        target: TargetBase,
        proposal: str = "rw",
        proposal_args: dict[str, Any] | None = None,
        executor=None,
        seed: int | None = None,
    ) -> None:
        proposal_args = {} if proposal_args is None else dict(proposal_args)
        if executor is None:
            executor = SequentialExecutor()
        self.target = target
        self.executor = executor
        self.rng = set_seed(seed, executor)

        # Create forward kernel
        proposal_args["rng"] = self.rng
        forward_kernel = create_proposal(proposal, target, proposal_args, accept_reject=True)

        # Create L-kernel
        lkernel = AsymptoticLKernel()

        # Create sampler API
        self.api = SamplerAPI(
            initialiser=UniformInitialiser,
            initialiser_args={
                "target": target,
                "proposal": forward_kernel,
                "executor": executor,
                "rng": self.rng,
            },
            sampler=SMCS,
            sampler_args={
                "target": target,
                "forward_kernel": forward_kernel,
                "lkernel": lkernel,
                "executor": executor,
                "rng": self.rng,
            },
        )

    def run(
        self, num_samples: int, num_iters: int, record_states: bool = False, verbose: bool = False
    ) -> tuple[SMCState, SMCStatistics] | list[SMCState]:
        dim = (
            self.target.constrained_dim
            if hasattr(self.target, "constrained_dim")
            else self.target.dim
        )
        smc_statistics = SMCStatistics(num_samples, dim, self.executor)
        return self.api.run(num_samples, num_iters, smc_statistics, record_states, verbose)


class SMCSampler(BaseAPI):
    def __init__(
        self,
        target: TargetBase,
        proposal: str = "rw",
        proposal_args: dict[str, Any] | None = None,
        lkernel: str = "reverse_proposal",
        recycling_scheme: str = "none",
        executor=None,
        seed: int | None = None,
    ) -> None:
        proposal_args = {} if proposal_args is None else dict(proposal_args)
        if executor is None:
            executor = SequentialExecutor()
        self.target = target
        self.executor = executor
        self.rng = set_seed(seed, executor)

        # Create forward kernel
        proposal_args["rng"] = self.rng
        forward_kernel = create_proposal(proposal, target, proposal_args)

        # Create L-kernel
        lkernel = create_lkernel(lkernel, forward_kernel, executor)

        # Create recycling scheme
        recycling = create_recycling(recycling_scheme, executor, forward_kernel)

        # Create sampler API
        self.api = SamplerAPI(
            initialiser=GaussianInitialiser,
            initialiser_args={
                "target": target,
                "proposal": forward_kernel,
                "executor": executor,
                "rng": self.rng,
            },
            sampler=SMCS,
            sampler_args={
                "target": target,
                "forward_kernel": forward_kernel,
                "lkernel": lkernel,
                "recycling": recycling,
                "executor": executor,
                "rng": self.rng,
            },
        )

    def run(
        self, num_samples: int, num_iters: int, record_states: bool = False, verbose: bool = False
    ) -> tuple[SMCState, SMCStatistics] | list[SMCState]:
        dim = (
            self.target.constrained_dim
            if hasattr(self.target, "constrained_dim")
            else self.target.dim
        )
        smc_statistics = SMCStatistics(num_samples, dim, self.executor)
        return self.api.run(num_samples, num_iters, smc_statistics, record_states, verbose)


class AdaptiveSMCSampler(BaseAPI):
    def __init__(
        self,
        target: TargetBase,
        lkernel: str = "reverse_proposal",
        recycling_scheme: str = "none",
        executor=None,
        seed: int | None = None,
    ) -> None:
        if executor is None:
            executor = SequentialExecutor()
        self.target = target
        self.executor = executor
        self.rng = set_seed(seed, executor)

        # Create forward kernel
        proposal_args = {"step_size": 0.5, "rng": self.rng}
        forward_kernel = create_proposal("nuts", target, proposal_args)

        # Create L-kernel
        lkernel = create_lkernel(lkernel, forward_kernel, executor)

        # Create recycling scheme
        self.recycling = create_recycling(recycling_scheme, executor, forward_kernel)

        # Instantiate sampler components
        self.initialiser = GaussianInitialiser(target, forward_kernel, executor, self.rng)
        self.adaption = ParallelWindowedAdaption(
            target, forward_kernel, lkernel, self.recycling, executor, self.rng
        )

    def run(
        self, num_samples: int, num_iters: int, record_states: bool = False, verbose: bool = False
    ) -> tuple[SMCState, SMCStatistics]:
        dim = (
            self.target.constrained_dim
            if hasattr(self.target, "constrained_dim")
            else self.target.dim
        )
        smc_statistics = SMCStatistics(num_samples, dim, self.executor)

        # Initialise samples
        initial_state = self.initialiser.init(num_samples)

        # Initialise proposal hyperparameters
        start_time = time()
        smc_state, forward_kernel, lkernel = self.adaption.adapt(initial_state, smc_statistics)
        smc_statistics.adaption_time = time() - start_time
        smc_statistics.adaption_K = smc_statistics.K

        # Instantiate sampler
        sampler = SMCS(
            target=self.target,
            forward_kernel=forward_kernel,
            lkernel=lkernel,
            recycling=self.recycling,
            executor=self.executor,
            rng=self.rng,
        )

        # Generate samples
        smc_state = sampler.sample(smc_state, smc_statistics, num_iters, record_states, verbose)

        smc_statistics.total_run_time = smc_statistics.adaption_time + smc_statistics.run_time

        return smc_state, smc_statistics


class TemperedSMCSampler(BaseAPI):
    def __init__(
        self,
        target: TargetBase,
        proposal: str = "rw",
        proposal_args: dict[str, Any] | None = None,
        tempering_scheme: str = "linear",
        recycling_scheme: str = "none",
        executor=None,
        seed: int | None = None,
    ) -> None:
        proposal_args = {} if proposal_args is None else dict(proposal_args)
        if executor is None:
            executor = SequentialExecutor()
        if not isinstance(executor, SequentialExecutor):
            raise ValueError(
                "Parallel execution is currently not supported for tempered SMC samplers."
            )

        self.target = target
        self.executor = executor
        self.rng = set_seed(seed, executor)

        # Create forward kernel
        proposal_args["rng"] = self.rng
        forward_kernel = create_proposal(proposal, target, proposal_args, accept_reject=True)

        # Create tempering scheme
        tempering_scheme = create_tempering(tempering_scheme)

        # Create recycling scheme. BNC estimates each iteration's constant from the density of the
        # move, which the tempered sampler's accept/reject kernels do not have.
        if recycling_scheme == "bnc":
            raise ValueError(
                "BNC recycling is not available for the tempered SMC sampler, whose accept/reject "
                "moves have no proposal density. Use 'nc', 'ess' or 'cess' instead."
            )
        recycling_scheme = create_recycling(recycling_scheme, executor)

        # Create sampler API
        self.api = SamplerAPI(
            initialiser=TemperedInitialiser,
            initialiser_args={
                "target": target,
                "proposal": forward_kernel,
                "executor": executor,
                "rng": self.rng,
            },
            sampler=TemperedSMCS,
            sampler_args={
                "target": target,
                "forward_kernel": forward_kernel,
                "tempering": tempering_scheme,
                "recycling_scheme": recycling_scheme,
                "executor": executor,
                "rng": self.rng,
            },
        )

    def run(
        self, num_samples: int, num_iters: int, record_states: bool = False, verbose: bool = False
    ) -> SMCState:
        dim = (
            self.target.constrained_dim
            if hasattr(self.target, "constrained_dim")
            else self.target.dim
        )
        smc_statistics = TemperedSMCStatistics(num_samples, num_iters, dim, self.executor)
        initial_state = self.api.initialiser.init(num_samples, num_iters, self.api.sampler)
        final_state = self.api.sampler.sample(
            initial_state, smc_statistics, num_iters, record_states, verbose
        )

        return final_state
