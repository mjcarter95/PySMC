from abc import ABC, abstractmethod

import autograd.numpy as np
import numpy.typing as npt
from numpy.random import Generator

from pysmc.state import SMCState
from pysmc.target import TargetBase


class ProposalBase(ABC):
    #: Whether the proposal uses the gradient of the target's log density. If not, the samplers
    #: never evaluate it, and the target needn't define ``logpdfgrad``.
    uses_gradients = False

    def __init__(self) -> None:
        self.target: TargetBase = None
        self.rng: Generator = None

    @abstractmethod
    def propose(self, smc_state: SMCState) -> SMCState:
        pass

    @abstractmethod
    def logpdf(self, smc_state: SMCState) -> npt.NDArray[np.float64]:
        pass


def require_gradients(target, proposal_name):
    """Raise a TypeError unless ``target`` has a callable ``logpdfgrad``."""
    if not callable(getattr(target, "logpdfgrad", None)):
        raise TypeError(
            f"{proposal_name} needs the gradient of the target's log density, but "
            f"{type(target).__name__} has no logpdfgrad method. The random-walk proposal doesn't "
            "need gradients."
        )
