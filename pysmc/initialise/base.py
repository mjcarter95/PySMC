from abc import ABC, abstractmethod

import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor
from pysmc.state import SMCState


class InitialiserBase(ABC):
    def __init__(self, target, proposal, executor=None, rng=None):
        if executor is None:
            executor = SequentialExecutor()
        if rng is None:
            rng = np.random.default_rng()
        self.target = target
        self.proposal = proposal
        self.executor = executor
        self.rng = rng

    @abstractmethod
    def init(self, num_particles) -> SMCState:
        pass
