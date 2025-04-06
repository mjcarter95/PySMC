from abc import ABC, abstractmethod

from pysmc.state import SMCState

class TemperingBase(ABC):
    @abstractmethod
    def calculate_phi(self,
                      smc_state : SMCState
                      ) -> SMCState:
        pass