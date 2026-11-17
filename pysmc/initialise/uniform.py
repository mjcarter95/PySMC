import autograd.numpy as np
from scipy.stats import uniform

from pysmc.initialise.base import InitialiserBase
from pysmc.state import SMCState


class UniformInitialiser(InitialiserBase):
    def init(self, num_particles) -> SMCState:
        smc_state = SMCState(self.target, num_particles, self.executor)
        smc_state.positions = uniform.rvs(
            size=(smc_state.num_particles_local, self.target.dim), random_state=self.rng
        )
        smc_state.momenta = np.zeros_like(smc_state.positions)
        smc_state.log_pdfs = self.target.logpdf(smc_state.positions)
        smc_state.log_pdf_grads = self.target.logpdfgrad(smc_state.positions)
        smc_state.log_weights = np.full(smc_state.num_particles_local, -np.log(num_particles))
        smc_state.log_normalising_constant = 0.0
        smc_state.normalised_weights = np.ones(smc_state.num_particles_local) / num_particles

        return smc_state
