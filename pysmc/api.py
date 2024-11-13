import autograd.numpy as np

from abc import ABC, abstractmethod
from scipy.stats import multivariate_normal

from pysmc.executor.sequential import SequentialExecutor
from pysmc.initialise import UniformInitialiser, GaussianInitialiser
from pysmc.smc_sampler import SMCSampler as SMCS, SMCStatistics
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel
from pysmc.lkernel.asymptotic_lkernel import AsymptoticLKernel
from pysmc.proposal.rw import RWProposal, RWProposalAcceptReject
from pysmc.proposal.hmc import HMCProposal, HMCProposalAcceptReject
from pysmc.proposal.nuts import NUTSProposal, NUTSProposalAcceptReject
from pysmc.recycling.none import NoRecycling
from pysmc.recycling.ess import ESSRecycling
from pysmc.recycling.cess import CESSRecycling
from pysmc.recycling.nc import NCRecycling
from pysmc.recycling.bnc import BNCRecycling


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
        raise ValueError(f"Invalid proposal, available proposals are: {available_proposals.join(', ')}.")


def create_lkernel(lkernel, target, forward_kernel):
    available_lkernels = ["reverse_proposal", "gaussian_approx"]
    if lkernel == "reverse_proposal":
        return ForwardLKernel(target=target, forward_kernel=forward_kernel)
    elif lkernel == "gaussian_approx":
        return GaussianApproxLKernel(target=target, forward_kernel=forward_kernel)
    else:
        raise ValueError(f"Invalid L-kernel, available L-kernels are: {available_lkernels.join(', ')}.")

def create_recycling(recycling_scheme):
    available_recycling_schemes = ["none", "ess", "cess", "nc", "bnc"]
    if recycling_scheme == "none":
        return NoRecycling()
    elif recycling_scheme == "ess":
        return ESSRecycling()
    elif recycling_scheme == "cess":
        return CESSRecycling()
    elif recycling_scheme == "nc":
        return NCRecycling()
    elif recycling_scheme == "bnc":
        return BNCRecycling()
    else:
        raise ValueError(f"Invalid recycling scheme, available recycling schemes are: {available_recycling_schemes.join(', ')}.")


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
        final_state = self.sampler.sample(initial_state, smc_statistics, num_iters, record_states, verbose)

        return final_state


class ParallelMCMC(BaseAPI):
    def __init__(self, target, proposal="rw", proposal_args={}, executor=SequentialExecutor()):
        self.target = target
        self.executor = executor

        # Create forward kernel
        forward_kernel = create_proposal(proposal, target, proposal_args, accept_reject=True)

        # Create L-kernel
        lkernel = AsymptoticLKernel()

        # Create sampler
        self.sampler = SamplerAPI(
            initialiser=UniformInitialiser,
            initialiser_args={"target": target, "proposal": forward_kernel},
            sampler=SMCS,
            sampler_args={"target": target, "forward_kernel": forward_kernel, "lkernel": lkernel, "executor": executor},
        )

    def run(self, num_samples, num_iters, record_states=False, verbose=False):
        smc_statistics = SMCStatistics(num_samples, num_iters, self.target.dim, self.executor)
        return self.sampler.run(num_samples, num_iters, smc_statistics, record_states, verbose)

class SMCSampler(BaseAPI):
    def __init__(
        self,
        target,
        proposal="rw",
        proposal_args={},
        lkernel="reverse_proposal",
        recycling_scheme="none",
        executor=SequentialExecutor()
    ):
        self.target = target
        self.executor = executor

        # Create forward kernel
        forward_kernel = create_proposal(proposal, target, proposal_args)

        # Create L-kernel
        lkernel = create_lkernel(lkernel, target, forward_kernel)

        # Create recycling scheme
        recycling = create_recycling(recycling_scheme)

        # Create sampler
        self.sampler = SamplerAPI(
            initialiser=GaussianInitialiser,
            initialiser_args={"target": target, "proposal": forward_kernel},
            sampler=SMCS,
            sampler_args={"target": target, "forward_kernel": forward_kernel, "lkernel": lkernel, "recycling": recycling, "executor": executor},
        )

    def run(self, num_samples, num_iters, record_states=False, verbose=False):
        smc_statistics = SMCStatistics(num_samples, num_iters, self.target.dim, self.executor)
        return self.sampler.run(num_samples, num_iters, smc_statistics, record_states, verbose)

