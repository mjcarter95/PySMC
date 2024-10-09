import autograd.numpy as np

from pysmc.state import SMCState


class InitialiserBase:
    def __init__(self, target, proposal, executor):
        self.target = target
        self.proposal = proposal
        self.executor = executor

    def init(self, N) -> SMCState:
        pass
