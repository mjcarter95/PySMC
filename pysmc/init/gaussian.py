import autograd.numpy as np

from scipy.stats import multivariate_normal

from pysmc.init.init_base import InitialiserBase
from pysmc.state import SMCState
from pysmc.importance_sampling import normalise_weights


class GaussianInitialiser(InitialiserBase):
    def init(self, N) -> SMCState:
        positions = multivariate_normal.rvs(mean=np.zeros(self.target.dim), cov=np.eye(self.target.dim), size=N)
        momenta = np.zeros_like(positions)
        log_pdfs = self.target.logpdf(positions)
        log_pdf_grads = self.target.logpdfgrad(positions)
        log_weights = log_pdfs - multivariate_normal.logpdf(positions, mean=np.zeros(self.target.dim), cov=np.eye(self.target.dim))
        normalised_weights, log_normalising_constant = normalise_weights(log_weights, self.executor)

        return SMCState(positions, momenta, log_pdfs, log_pdf_grads, log_weights, log_normalising_constant, normalised_weights)
