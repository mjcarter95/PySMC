import autograd.numpy as np

from abc import ABC, abstractmethod
from scipy.stats import uniform, multivariate_normal

from pysmc.state import SMCState
from pysmc.executor.sequential import SequentialExecutor
from pysmc.importance_sampling import normalise_weights


class InitialiserBase(ABC):
    def __init__(self, target, proposal, executor=SequentialExecutor()):
        self.target = target
        self.proposal = proposal
        self.executor = executor

    @abstractmethod
    def init(self, N) -> SMCState:
        pass


class UniformInitialiser(InitialiserBase):
    def init(self, N) -> SMCState:
        positions = uniform.rvs(size=(N, self.target.dim))
        momenta = np.zeros_like(positions)
        log_pdfs = self.target.logpdf(positions)
        log_pdf_grads = self.target.logpdfgrad(positions)
        log_weights = np.zeros(N)
        log_normalising_constant = 0.0
        normalised_weights = np.ones(N) / N

        return SMCState(positions, momenta, log_pdfs, log_pdf_grads, log_weights, log_normalising_constant, normalised_weights)


class GaussianInitialiser(InitialiserBase):
    def init(self, N) -> SMCState:
        positions = multivariate_normal.rvs(mean=np.zeros(self.target.dim), cov=np.eye(self.target.dim), size=N)
        momenta = np.zeros_like(positions)
        log_pdfs = self.target.logpdf(positions)
        log_pdf_grads = self.target.logpdfgrad(positions)
        log_weights = log_pdfs - multivariate_normal.logpdf(positions, mean=np.zeros(self.target.dim), cov=np.eye(self.target.dim))
        normalised_weights, log_normalising_constant = normalise_weights(log_weights, self.executor)

        return SMCState(positions, momenta, log_pdfs, log_pdf_grads, log_weights, log_normalising_constant, normalised_weights)
