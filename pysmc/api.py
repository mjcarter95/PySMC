import autograd.numpy as np

from abc import ABC, abstractmethod
from scipy.stats import multivariate_normal

from pysmc.executor.sequential import SequentialExecutor
from pysmc.initialise import UniformInitialiser, GaussianInitialiser
from pysmc.smc_sampler import SMCSampler
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.lkernel.asymptotic_lkernel import AsymptoticLKernel
from pysmc.proposal.rw import RWProposal, RWProposalAcceptReject
from pysmc.proposal.hmc import HMCProposal, HMCProposalAcceptReject
from pysmc.proposal.nuts import NUTSProposal, NUTSProposalAcceptReject



class BaseAPI(ABC):
    def __init__(self, initialiser, sampler, initialiser_args=None, sampler_args=None, executor=SequentialExecutor()):
        self.initialiser = initialiser
        self.initialiser_args = initialiser_args
        self.sampler = sampler
        self.sampler_args = sampler_args
        self.executor = executor

    @abstractmethod
    def run(self, num_samples, num_iters, verbose=False):
        pass


class SamplerAPI(BaseAPI):
    def __init__(self, initialiser, initialiser_args, sampler, sampler_args, executor=SequentialExecutor()):
        self.initialiser = initialiser(**initialiser_args)
        self.sampler = sampler(**sampler_args)

    def run(self, num_samples, num_iters, verbose=False):
        initial_state = self.initialiser.init(num_samples)
        final_state = self.sampler.sample(initial_state, num_iters, verbose)

        return final_state


class RWSMCSampler(BaseAPI):
    def __init__(self, target, proposal_args=None, lkernel=None, executor=SequentialExecutor()):
        self.target = target
        self.lkernel = lkernel
        self.executor = executor

        # Create forward kernel
        if proposal_args is None:
            proposal_args = {"cov": 1.0}
        forward_kernel = RandomWalkProposal(target=target, **proposal_args)

        # Create L-kernel
        if lkernel is None:
            lkernel = ForwardLKernel(target=target, forward_kernel=forward_kernel)

        # Create sampler
        self.sampler = SamplerAPI(
            initialiser=GaussianInitialiser,
            initialiser_args={"target": target, "proposal": forward_kernel},
            sampler=SMCSampler,
            sampler_args={"target": target, "forward_kernel": forward_kernel, "lkernel": lkernel},
            executor=executor
        )

    def run(self, num_samples, num_iters, verbose=False):
        return self.sampler.run(num_samples, num_iters, verbose)


class HMCSMCSampler(BaseAPI):
    def __init__(self, target, proposal_args=None, lkernel=None, executor=SequentialExecutor()):
        self.target = target
        self.lkernel = lkernel
        self.executor = executor

        # Create forward kernel
        if proposal_args is None:
            proposal_args = {"step_size": 0.5, "num_steps": 5}
        momentum_proposal = multivariate_normal(np.zeros(self.target.dim), np.eye(self.target.dim))
        forward_kernel = HMCProposal(target=target, momentum_proposal=momentum_proposal, **proposal_args)

        # Create L-kernel
        if lkernel is None:
            lkernel = ForwardLKernel(target=target, forward_kernel=forward_kernel)

        # Create sampler
        self.sampler = SamplerAPI(
            initialiser=GaussianInitialiser,
            initialiser_args={"target": target, "proposal": forward_kernel},
            sampler=SMCSampler,
            sampler_args={"target": target, "forward_kernel": forward_kernel, "lkernel": lkernel},
            executor=executor
        )

    def run(self, num_samples, num_iters, verbose=False):
        print(f"Running HMC SMC sampler with {num_samples} samples and {num_iters} iterations.")
        return self.sampler.run(num_samples, num_iters, verbose)


class NUTSSMCSampler(BaseAPI):
    def __init__(self, target, proposal_args=None, lkernel=None, executor=SequentialExecutor()):
        self.target = target
        self.lkernel = lkernel
        self.executor = executor

        # Create forward kernel
        if proposal_args is None:
            proposal_args = {"step_size": 0.5}
        momentum_proposal = multivariate_normal(np.zeros(self.target.dim), np.eye(self.target.dim))
        forward_kernel = NUTSProposal(target=target, momentum_proposal=momentum_proposal, **proposal_args)

        # Create L-kernel
        if lkernel is None:
            lkernel = ForwardLKernel(target=target, forward_kernel=forward_kernel)

        # Create sampler
        self.sampler = SamplerAPI(
            initialiser=GaussianInitialiser,
            initialiser_args={"target": target, "proposal": forward_kernel},
            sampler=SMCSampler,
            sampler_args={"target": target, "forward_kernel": forward_kernel, "lkernel": lkernel},
            executor=executor
        )

    def run(self, num_samples, num_iters, verbose=False):
        print(f"Running HMC SMC sampler with {num_samples} samples and {num_iters} iterations.")
        return self.sampler.run(num_samples, num_iters, verbose)


class RWParallelMCMC(BaseAPI):
    def __init__(self, target, proposal_args=None, executor=SequentialExecutor()):
        self.target = target
        self.executor = executor

        # Create forward kernel
        if proposal_args is None:
            proposal_args = {"cov": 1.0}
        forward_kernel = RWProposalAcceptReject(target=target, **proposal_args)

        # Create L-kernel
        lkernel = AsymptoticLKernel()

        # Create sampler
        self.sampler = SamplerAPI(
            initialiser=UniformInitialiser,
            initialiser_args={"target": target, "proposal": forward_kernel},
            sampler=SMCSampler,
            sampler_args={"target": target, "forward_kernel": forward_kernel, "lkernel": lkernel},
            executor=executor
        )

    def run(self, num_samples, num_iters, verbose=False):
        return self.sampler.run(num_samples, num_iters, verbose)


class HMCParallelMCMC(BaseAPI):
    def __init__(self, target, proposal_args=None, executor=SequentialExecutor()):
        self.target = target
        self.executor = executor

        # Create forward kernel
        if proposal_args is None:
            proposal_args = {"step_size": 0.5, "num_steps": 5}
        momentum_proposal = multivariate_normal(np.zeros(self.target.dim), np.eye(self.target.dim))
        forward_kernel = HMCProposalAcceptReject(target=target, momentum_proposal=momentum_proposal, **proposal_args)

        # Create L-kernel
        lkernel = AsymptoticLKernel()

        # Create sampler
        self.sampler = SamplerAPI(
            initialiser=UniformInitialiser,
            initialiser_args={"target": target, "proposal": forward_kernel},
            sampler=SMCSampler,
            sampler_args={"target": target, "forward_kernel": forward_kernel, "lkernel": lkernel},
            executor=executor
        )

    def run(self, num_samples, num_iters, verbose=False):
        return self.sampler.run(num_samples, num_iters, verbose)


class NUTSParallelMCMC(BaseAPI):
    def __init__(self, target, proposal_args=None, executor=SequentialExecutor()):
        self.target = target
        self.executor = executor

        # Create forward kernel
        if proposal_args is None:
            proposal_args = {"step_size": 0.5}
        momentum_proposal = multivariate_normal(np.zeros(self.target.dim), np.eye(self.target.dim))
        forward_kernel = NUTSProposalAcceptReject(target=target, momentum_proposal=momentum_proposal, **proposal_args)

        # Create L-kernel
        lkernel = AsymptoticLKernel()

        # Create sampler
        self.sampler = SamplerAPI(
            initialiser=UniformInitialiser,
            initialiser_args={"target": target, "proposal": forward_kernel},
            sampler=SMCSampler,
            sampler_args={"target": target, "forward_kernel": forward_kernel, "lkernel": lkernel},
            executor=executor
        )

    def run(self, num_samples, num_iters, verbose=False):
        return self.sampler.run(num_samples, num_iters, verbose)
