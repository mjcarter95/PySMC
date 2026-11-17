import autograd.numpy as np
from scipy.stats import multivariate_normal

from pysmc.importance_sampling import normalise_weights
from pysmc.initialise.base import InitialiserBase
from pysmc.state import SMCState


class TemperedInitialiser(InitialiserBase):
    def init(self, num_particles, num_iters, sampler) -> SMCState:
        smc_state = SMCState(self.target, num_particles, self.executor)
        smc_state.num_iters = num_iters
        smc_state.phi_old, smc_state.phi = 0.0, 0.0
        smc_state.positions = multivariate_normal.rvs(
            mean=np.zeros(self.target.dim),
            cov=np.eye(self.target.dim),
            size=smc_state.num_particles_local,
            random_state=self.rng,
        )
        smc_state.log_pdfs = self.target.logpdf(smc_state.positions, phi=0.0)
        smc_state = sampler.tempering.calculate_phi(smc_state)
        smc_state.momenta = np.zeros_like(smc_state.positions)
        smc_state.log_pdfs = self.target.logpdf(smc_state.positions, smc_state.phi)
        smc_state.log_pdf_grads = self.target.logpdfgrad(smc_state.positions, smc_state.phi)
        # Importance weights pi(x) / q(x), scaled by 1/N so that logsumexp(log_weights) is the
        # log of the importance-sampling estimate of the normalising constant.
        smc_state.log_weights = (
            smc_state.log_pdfs
            - multivariate_normal.logpdf(
                smc_state.positions, mean=np.zeros(self.target.dim), cov=np.eye(self.target.dim)
            )
            - np.log(smc_state.num_particles)
        )
        smc_state.normalised_weights, smc_state.log_normalising_constant = normalise_weights(
            smc_state.log_weights, self.executor
        )

        return smc_state
