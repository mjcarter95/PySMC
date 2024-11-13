import autograd.numpy as np

from abc import ABC, abstractmethod
from scipy.stats import multivariate_normal

from pysmc.executor.sequential import SequentialExecutor
from pysmc.initialise import UniformInitialiser, GaussianInitialiser
from pysmc.smc_sampler import SMCSampler as SMCS
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.lkernel.gaussian_lkernel import GaussianApproxLKernel
from pysmc.lkernel.asymptotic_lkernel import AsymptoticLKernel
from pysmc.proposal.rw import RWProposal, RWProposalAcceptReject
from pysmc.proposal.hmc import HMCProposal, HMCProposalAcceptReject
from pysmc.proposal.nuts import NUTSProposal, NUTSProposalAcceptReject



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

    def run(self, num_samples, num_iters, verbose=False):
        initial_state = self.initialiser.init(num_samples)
        final_state = self.sampler.sample(initial_state, num_iters, verbose)

        return final_state


def create_proposal(proposal, target, proposal_args, accept_reject=False):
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
        raise ValueError("Invalid proposal")


def create_lkernel(lkernel, target, forward_kernel):
    if lkernel == "reverse_proposal":
        return ForwardLKernel(target=target, forward_kernel=forward_kernel)
    elif lkernel == "gaussian_approx":
        return GaussianApproxLKernel(target=target, forward_kernel=forward_kernel)
    else:
        raise ValueError("Invalid L-kernel")


class SMCSampler(BaseAPI):
    def __init__(self, target, proposal="rw", proposal_args=None, lkernel="reverse_proposal", executor=SequentialExecutor()):
        self.target = target
        self.lkernel = lkernel
        self.executor = executor

        # Create forward kernel
        forward_kernel = create_proposal(proposal, target, proposal_args)

        # Create L-kernel
        lkernel = create_lkernel(lkernel, target, forward_kernel)

        # Create sampler
        self.sampler = SamplerAPI(
            initialiser=GaussianInitialiser,
            initialiser_args={"target": target, "proposal": forward_kernel},
            sampler=SMCS,
            sampler_args={"target": target, "forward_kernel": forward_kernel, "lkernel": lkernel, "executor": executor},
        )

    def run(self, num_samples, num_iters, verbose=False):
        return self.sampler.run(num_samples, num_iters, verbose)


class ParallelMCMC(BaseAPI):
    def __init__(self, target, proposal="rw", proposal_args=None, executor=SequentialExecutor()):
        self.target = target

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

    def run(self, num_samples, num_iters, verbose=False):
        return self.sampler.run(num_samples, num_iters, verbose)
