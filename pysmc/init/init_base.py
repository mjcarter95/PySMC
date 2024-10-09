import autograd.numpy as np

from pysmc.state import SMCState


class InitialiserBase:
    def __init__(self, target, proposal):
        self.target = target
        self.proposal = proposal

    def init(self, N) -> SMCState:
        pass
