import autograd.numpy as np

from abc import ABC, abstractmethod
from tqdm import tqdm
from time import time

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

    def sample(self, smc_state, smc_statistics, num_iters, record_states=False, verbose=False):
        start_time = time()

        smc_states = []
        for k in tqdm(range(num_iters), "Sampling"):
            smc_state, smc_statistics = self.step(k, smc_statistics, smc_state)
            if record_states:
                smc_states.append(smc_state)

        # Recycle mean and variance estimates
        smc_statistics = self.recycling.recycle_mean(smc_statistics)
        smc_statistics = self.recycling.recycle_variance(smc_statistics)

        smc_statistics.run_time = time() - start_time

        return smc_states if record_states else smc_state, smc_statistics

    @abstractmethod
    def step(self, smc_statistics, smc_state):
        pass
