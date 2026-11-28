from abc import ABC, abstractmethod

import autograd.numpy as np
import numpy.typing as npt

from pysmc.random import ParticleRandom
from pysmc.state import SMCState
from pysmc.target import TargetBase


class ProposalBase(ABC):
    #: Whether the proposal uses the gradient of the target's log density. If not, the samplers
    #: never evaluate it, and the target needn't define ``logpdfgrad``.
    uses_gradients = False

    def __init__(self) -> None:
        self.target: TargetBase = None
        self.rng: ParticleRandom = None

    @abstractmethod
    def propose(self, smc_state: SMCState) -> SMCState:
        pass

    @abstractmethod
    def logpdf(self, smc_state: SMCState) -> npt.NDArray[np.float64]:
        pass


def stored_gradients(smc_state, proposal_name):
    """The state's gradients at its positions, as a float array of shape (N, dim).

    Gradient-based proposals start each move from the log densities and gradients the state
    already holds, which are at the current temperature: the initialisers evaluate them,
    ``update_samples`` and resampling keep them with their particles, and the tempered sampler
    re-evaluates them when the temperature changes. A state that keeps no gradients
    (``gradients=False``) has none to start from.
    """
    if not smc_state.gradients:
        raise ValueError(
            f"{proposal_name} needs the gradients of the log density at the particles, but the "
            "state keeps none (it was created with gradients=False)."
        )
    return np.array(smc_state.log_pdf_grads, dtype=float).reshape(smc_state.positions.shape)


def require_gradients(target, proposal_name):
    """Raise a TypeError unless ``target`` has a callable ``logpdfgrad``."""
    if not callable(getattr(target, "logpdfgrad", None)):
        raise TypeError(
            f"{proposal_name} needs the gradient of the target's log density, but "
            f"{type(target).__name__} has no logpdfgrad method. The random-walk proposal doesn't "
            "need gradients."
        )
