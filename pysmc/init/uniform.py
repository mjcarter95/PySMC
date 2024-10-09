import autograd.numpy as np

from scipy.stats import uniform

from pysmc.init.init_base import InitialiserBase
from pysmc.state import SMCState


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
