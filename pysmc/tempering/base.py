from abc import ABC, abstractmethod

from pysmc.executor.sequential import SequentialExecutor
from pysmc.state import SMCState


class TemperingBase(ABC):
    """Chooses the temperature phi of each iteration of a tempered sampler.

    Args:
        executor: Executor the sampler runs on, for schemes that reduce over all particles.
            Defaults to a single process.
    """

    def __init__(self, executor=None):
        if executor is None:
            executor = SequentialExecutor()
        self.executor = executor

    @abstractmethod
    def calculate_phi(self, smc_state: SMCState) -> SMCState:
        """Set ``phi_old`` to the current temperature and ``phi`` to the next one."""
