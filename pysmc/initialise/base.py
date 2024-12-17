from abc import ABC, abstractmethod

from pysmc.state import SMCState
from pysmc.executor.sequential import SequentialExecutor


class InitialiserBase(ABC):
    def __init__(self, target, proposal, executor=SequentialExecutor()):
        self.target = target
        self.proposal = proposal
        self.executor = executor

    @abstractmethod
    def init(self, num_particles) -> SMCState:
        pass
