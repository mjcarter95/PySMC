import autograd.numpy as np
import numpy.typing as npt

from abc import ABC, abstractmethod

from state import SMCState
from pysmc.target import BaseTarget

class BaseProposal(ABC):
    def __init__(self) -> None:
        self.target : BaseTarget = None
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
