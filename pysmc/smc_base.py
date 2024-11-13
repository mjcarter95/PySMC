import autograd.numpy as np

from abc import ABC, abstractmethod

from pysmc.executor.sequential import SequentialExecutor
from pysmc.resampling import MultinomialResampling
from pysmc.weight_updater import WeightUpdater
from pysmc.recycling.none import NoRecycling


class SMCBase(ABC):
    def __init__(self, target, forward_kernel, lkernel, recycling=NoRecycling(), executor=SequentialExecutor()):
        self.target = target  # Target distribution
        self.forward_kernel = forward_kernel  # Forward kernel distribution
        self.lkernel = lkernel  # L-kernel distribution
        self.recycling = recycling  # Recycling scheme
        self.executor = executor # Executor (Sequential, MPI)

        self.resample_method = MultinomialResampling()
        self.weight_updater = WeightUpdater(self.target, self.forward_kernel, self.lkernel, self.executor)

    @abstractmethod
    def sample(self, initial_state, num_iters, verbose=False):
        pass
