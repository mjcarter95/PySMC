import autograd.numpy as np

from abc import ABC, abstractmethod
from pysmc.executor.sequential import SequentialExecutor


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
