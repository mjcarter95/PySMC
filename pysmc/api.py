import autograd.numpy as np

from abc import ABC, abstractmethod
from scipy.stats import multivariate_normal

from pysmc.executor.sequential import SequentialExecutor
from pysmc.initialise import UniformInitialiser, GaussianInitialiser, TemperedInitialiser
from pysmc.smc_sampler import SMCSampler as SMCS, SMCStatistics
from pysmc.tempered_smc_sampler import TemperedSMCSampler as TemperedSMCS, TemperedSMCStatistics
from pysmc.lkernel import ForwardLKernel, GaussianApproxLKernel, AsymptoticLKernel
from pysmc.proposal import RWProposal, RWProposalAcceptReject, HMCProposal, HMCProposalAcceptReject, NUTSProposal, NUTSProposalAcceptReject
from pysmc.recycling import NoRecycling, ESSRecycling, CESSRecycling, NCRecycling, BNCRecycling
from pysmc.tempering import LinearTempering, AdaptiveTempering
from pysmc.adaption import ParallelWindowedAdaption

from time import time


def set_seed(seed, rank=0):
    if seed:
        return np.random.RandomState(seed)

    return np.random.RandomState(int(time()) + rank)


def create_proposal(proposal, target, proposal_args, accept_reject=False):
    available_proposals = ["rw", "hmc", "nuts"]
    if proposal == "rw":
        if proposal_args is None:
            proposal_args = {"cov": 1.0}
        if accept_reject:
            return RWProposalAcceptReject(target=target, **proposal_args)
        else:
            return RWProposal(target=target, **proposal_args)
    elif proposal == "hmc":
        if proposal_args is None:
            proposal_args = {"step_size": 0.5, "num_steps": 5}
        momentum_proposal = multivariate_normal(np.zeros(target.dim), np.eye(target.dim))
        if accept_reject:
            return HMCProposalAcceptReject(target=target, momentum_proposal=momentum_proposal, **proposal_args)
        else:
            return HMCProposal(target=target, momentum_proposal=momentum_proposal, **proposal_args)
    elif proposal == "nuts":
        if proposal_args is None:
            proposal_args = {"step_size": 0.5}
        momentum_proposal = multivariate_normal(np.zeros(target.dim), np.eye(target.dim))
        if accept_reject:
            return NUTSProposalAcceptReject(target=target, momentum_proposal=momentum_proposal, **proposal_args)
        else:
            return NUTSProposal(target=target, momentum_proposal=momentum_proposal, **proposal_args)
    else:
        raise ValueError(f"Invalid proposal, available proposals are: {', '.join(available_proposals)}.")


def create_lkernel(lkernel, forward_kernel, exector=SequentialExecutor()):
    available_lkernels = ["reverse_proposal", "gaussian_approximation"]
    if lkernel == "reverse_proposal":
        return ForwardLKernel(forward_kernel=forward_kernel)
    elif lkernel == "gaussian_approximation":
        return GaussianApproxLKernel(executor=exector)
    else:
        raise ValueError(f"Invalid L-kernel, available L-kernels are: {', '.join(available_lkernels)}.")


def create_recycling(recycling_scheme, executor=SequentialExecutor()):
    available_recycling_schemes = ["none", "ess", "cess", "nc", "bnc"]
    if recycling_scheme == "none":
        return NoRecycling()
    elif recycling_scheme == "ess":
        return ESSRecycling(executor=executor)
    elif recycling_scheme == "cess":
        return CESSRecycling(executor=executor)
    elif recycling_scheme == "nc":
        return NCRecycling(executor=executor)
    elif recycling_scheme == "bnc":
        return BNCRecycling(executor=executor)
    else:
        raise ValueError(f"Invalid recycling scheme, available recycling schemes are: {', '.join(available_recycling_schemes)}.")


def create_tempering(tempering_scheme):
    available_tempering_schemes = ["linear", "adaptive"]
    if tempering_scheme == "linear":
        return LinearTempering()
    elif tempering_scheme == "adaptive":
        return AdaptiveTempering()
    else:
        raise ValueError(f"Invalid tempering scheme, available tempering schemes are: {', '.join(available_tempering_schemes)}.")



class BaseAPI(ABC):
    def __init__(self, initialiser, sampler, initialiser_args=None, sampler_args=None):
        self.initialiser = initialiser
        self.initialiser_args = initialiser_args
        self.sampler = sampler
        self.sampler_args = sampler_args

    @abstractmethod
    def run(self, num_samples, num_iters, verbose=False):
        pass


class SamplerAPI(BaseAPI):
    def __init__(self, initialiser, initialiser_args, sampler, sampler_args):
        self.initialiser = initialiser(**initialiser_args)
        self.sampler = sampler(**sampler_args)

    def run(self, num_samples, num_iters, smc_statistics, record_states=False, verbose=False):
        initial_state = self.initialiser.init(num_samples)
        initial_state.num_iters = num_iters
        final_state = self.sampler.sample(initial_state, smc_statistics, num_iters, record_states, verbose)

        return final_state


class MCMCSampler(BaseAPI):
    def __init__(self, target, proposal="rw", proposal_args={}, executor=SequentialExecutor(), seed=None):
        self.target = target
        self.executor = executor
        self.rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

        # Create forward kernel
        proposal_args["rng"] = self.rng
        forward_kernel = create_proposal(proposal, target, proposal_args, accept_reject=True)

        # Create L-kernel
        lkernel = AsymptoticLKernel()

        # Create sampler API
        self.api = SamplerAPI(
            initialiser=UniformInitialiser,
            initialiser_args={"target": target, "proposal": forward_kernel, "executor": executor, "rng": self.rng},
            sampler=SMCS,
            sampler_args={"target": target, "forward_kernel": forward_kernel, "lkernel": lkernel, "executor": executor, "rng": self.rng},
        )

    def run(self, num_samples, num_iters, record_states=False, verbose=False):
        smc_statistics = SMCStatistics(num_samples, self.target.dim, self.executor)
        return self.api.run(num_samples, num_iters, smc_statistics, record_states, verbose)


class SMCSampler(BaseAPI):
    def __init__(
        self,
        target,
        proposal="rw",
        proposal_args={},
        lkernel="reverse_proposal",
        recycling_scheme="none",
        executor=SequentialExecutor(),
        seed=None,
    ):
        self.target = target
        self.executor = executor
        self.rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

        # Create forward kernel
        proposal_args["rng"] = self.rng
        forward_kernel = create_proposal(proposal, target, proposal_args)

        # Create L-kernel
        lkernel = create_lkernel(lkernel, forward_kernel)

        # Create recycling scheme
        recycling = create_recycling(recycling_scheme)

        # Create sampler API
        self.api = SamplerAPI(
            initialiser=GaussianInitialiser,
            initialiser_args={"target": target, "proposal": forward_kernel, "executor": executor, "rng": self.rng},
            sampler=SMCS,
            sampler_args={"target": target, "forward_kernel": forward_kernel, "lkernel": lkernel, "recycling": recycling, "executor": executor, "rng": self.rng},
        )

    def run(self, num_samples, num_iters, record_states=False, verbose=False):
        smc_statistics = SMCStatistics(num_samples, self.target.dim, self.executor)
        return self.api.run(num_samples, num_iters, smc_statistics, record_states, verbose)


class AdaptiveSMCSampler(BaseAPI):
    def __init__(
        self,
        target,
        lkernel="reverse_proposal",
        recycling_scheme="none",
        executor=SequentialExecutor(),
        seed=None,
    ):
        self.target = target
        self.executor = executor
        self.rng = set_seed(seed, rank=0)

        # Create forward kernel
        proposal_args = {"step_size": 0.5, "rng": self.rng}
        forward_kernel = create_proposal("nuts", target, proposal_args)

        # Create L-kernel
        lkernel = create_lkernel(lkernel, forward_kernel)

        # Create recycling scheme
        self.recycling = create_recycling(recycling_scheme, executor)

        # Instantiate sampler components
        self.initialiser = GaussianInitialiser(target, forward_kernel, executor, self.rng)
        self.adaption = ParallelWindowedAdaption(target, forward_kernel, lkernel, self.recycling, executor, self.rng)

    def run(self, num_samples, num_iters, record_states=False, verbose=False):
        dim = self.target.constrained_dim if hasattr(self.target, "constrained_dim") else self.target.dim
        smc_statistics = SMCStatistics(num_samples, dim, self.executor)

        # Initialise samples
        initial_state = self.initialiser.init(num_samples)

        # Initialise proposal hyperparameters
        start_time = time()
        smc_state, forward_kernel, lkernel = self.adaption.adapt(initial_state, smc_statistics)
        smc_statistics.adaption_time = time() - start_time
        smc_statistics.adaption_K = smc_statistics.K

        # Instantiate sampler
        sampler = SMCS(target=self.target, forward_kernel=forward_kernel, lkernel=lkernel, recycling=self.recycling, executor=self.executor, rng=self.rng)

        # Generate samples
        smc_state = sampler.sample(smc_state, smc_statistics, num_iters, record_states, verbose)

        smc_statistics.total_run_time = smc_statistics.adaption_time + smc_statistics.run_time

        return smc_state, smc_statistics


class TemperedSMCSampler(BaseAPI):
    def __init__(
        self,
        target,
        proposal="rw",
        proposal_args={},
        tempering_scheme="linear",
        recycling_scheme="none",
        executor=SequentialExecutor(),
        seed=None,
    ):
        if not isinstance(executor, SequentialExecutor):
            raise ValueError("Parallel execution is currently not supported for tempered SMC samplers.")

        self.target = target
        self.executor = executor
        self.rng = np.random.default_rng(seed) if seed is not None else np.random.default_rng()

        # Create forward kernel
        proposal_args["rng"] = self.rng
        forward_kernel = create_proposal(proposal, target, proposal_args)

        # Create tempering scheme
        tempering_scheme = create_tempering(tempering_scheme)

        # Create recycling scheme
        recycling_scheme = create_recycling(recycling_scheme, executor)

        # Create sampler API
        self.api = SamplerAPI(
            initialiser=TemperedInitialiser,
            initialiser_args={"target": target, "proposal": forward_kernel, "executor": executor, "rng": self.rng},
            sampler=TemperedSMCS,
            sampler_args={"target": target, "forward_kernel": forward_kernel, "tempering": tempering_scheme, "recycling_scheme": recycling_scheme, "executor": executor, "rng": self.rng},
        )
    def run(self, num_samples, num_iters, record_states=False, verbose=False):
        smc_statistics = TemperedSMCStatistics(num_samples, num_iters, self.target.dim, self.executor)
        initial_state = self.api.initialiser.init(num_samples, num_iters, self.api.sampler)
        final_state = self.api.sampler.sample(initial_state, smc_statistics, num_iters, record_states, verbose)

        return final_state
