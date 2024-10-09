import autograd.numpy as np

from pysmc.state import SMCState

from pysmc.executor.sequential import SequentialExecutor


class InitialiserBase:
    def __init__(self, target, proposal, executor=SequentialExecutor()):
        self.target = target
        self.proposal = proposal
        self.executor = executor

    def init(self, N) -> SMCState:
        pass
