import autograd.numpy as np

from abc import ABC, abstractmethod
from pysmc.executor.sequential import SequentialExecutor
from pysmc.initialise import GaussianInitialiser
from pysmc.smc_sampler import SMCSampler
from pysmc.lkernel.forward_lkernel import ForwardLKernel
from pysmc.proposal.random_walk import RandomWalkProposal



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


class RWSMCSamplerAPI(BaseAPI):
    def __init__(self, target, lkernel=None, executor=SequentialExecutor()):
        self.target = target
        self.lkernel = lkernel
        self.executor = executor

        forward_kernel = RandomWalkProposal(target=target, cov=1.0)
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
