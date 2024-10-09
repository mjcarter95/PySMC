import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor
from pysmc.resample_method import MultinomialResample
from pysmc.importance_sampling import WeightUpdater


class SMCBase:
    def __init__(self, target, smc_state, forward_kernel, lkernel, executor=SequentialExecutor()):
        self.target = target  # Target distribution
        self.smc_state = smc_state  # State of the SMC algorithm
        self.forward_kernel = forward_kernel  # Forward kernel distribution
        self.lkernel = lkernel  # L-kernel distribution
        self.executor = executor # Executor (Sequential, MPI)

        self.resample_method = MultinomialResample()
        self.weight_updater = WeightUpdater(self.target, self.forward_kernel, self.lkernel, self.executor)


    def sample(self,  num_iters, verbose=False):
        pass
