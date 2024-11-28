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
    def init(self, num_particles) -> SMCState:
        pass


class UniformInitialiser(InitialiserBase):
    def init(self, num_particles) -> SMCState:
        smc_state = SMCState(self.target, num_particles, self.executor)
        smc_state.positions = uniform.rvs(size=(smc_state.num_particles_local, self.target.dim))
        smc_state.momenta = np.zeros_like(smc_state.positions)
        smc_state.log_pdfs = self.target.logpdf(smc_state.positions)
        smc_state.log_pdf_grads = self.target.logpdfgrad(smc_state.positions)
        smc_state.log_weights = np.zeros(smc_state.num_particles_local)
        smc_state.log_normalising_constant = 0.0
        smc_state.normalised_weights = np.ones(smc_state.num_particles_local) / num_particles

        return smc_state



class GaussianInitialiser(InitialiserBase):
    def init(self, num_particles) -> SMCState:
        smc_state = SMCState(self.target, num_particles, self.executor)
        smc_state.positions = multivariate_normal.rvs(mean=np.zeros(self.target.dim), cov=np.eye(self.target.dim), size=smc_state.num_particles_local)
        smc_state.momenta = np.zeros_like(smc_state.positions)
        smc_state.log_pdfs = self.target.logpdf(smc_state.positions)
        smc_state.log_pdf_grads = self.target.logpdfgrad(smc_state.positions)
        smc_state.log_weights = smc_state.log_pdfs - multivariate_normal.logpdf(smc_state.positions, mean=np.zeros(self.target.dim), cov=np.eye(self.target.dim))
        smc_state.normalised_weights, smc_state.log_normalising_constant = normalise_weights(smc_state.log_weights, self.executor)
        
        return smc_state


class TemperedInitialiser(InitialiserBase):
    def init(self, num_particles, num_iters, sampler) -> SMCState:
        smc_state = SMCState(self.target, num_particles, self.executor)
        smc_state.num_iters = num_iters
        smc_state.phi_old, smc_state.phi = 0.0, 0.0
        smc_state.positions = multivariate_normal.rvs(mean=np.zeros(self.target.dim), cov=np.eye(self.target.dim), size=smc_state.num_particles_local)
        smc_state.log_pdfs = self.target.logpdf(smc_state.positions, phi=0.0)
        smc_state = sampler.tempering.calculate_phi(smc_state)
        smc_state.momenta = np.zeros_like(smc_state.positions)
        smc_state.log_pdfs = self.target.logpdf(smc_state.positions, smc_state.phi)
        smc_state.log_pdf_grads = self.target.logpdfgrad(smc_state.positions, smc_state.phi)
        smc_state.log_weights = smc_state.log_pdfs - multivariate_normal.logpdf(smc_state.positions, mean=np.zeros(self.target.dim), cov=np.eye(self.target.dim))
        smc_state.normalised_weights, smc_state.log_normalising_constant = normalise_weights(smc_state.log_weights, self.executor)
        
        return smc_state