import autograd.numpy as np
import numpy.typing as npt

from abc import ABC, abstractmethod

from pysmc.state import SMCState
from pysmc.target import TargetBase

class ProposalBase(ABC):
    def __init__(self) -> None:
        self.target : TargetBase = None
        self.rng : np.random.RandomState = None

    @abstractmethod
    def propose(self,
                smc_state : SMCState
                ) -> SMCState:
        pass

    @abstractmethod
    def logpdf(self,
               smc_state : SMCState
               ) -> npt.NDArray[np.float_]:
        pass
