import autograd.numpy as np

from scipy.special import logsumexp
from pysmc.executor.sequential import Sequential


class SMCState:
    """Class to store the particles and their associated quantities."""

    def __init__(self, positions, momenta, log_pdfs, log_pdf_grads, log_weights, log_normalising_constant, normalised_weights, executor=None):
        self.positions = positions
        self.momenta = momenta
        self.log_pdfs = log_pdfs
        self.log_pdf_grads = log_pdf_grads
        self.log_weights = log_weights
        self.log_normalising_constant = log_normalising_constant
        self.normalised_weights = normalised_weights

        if executor is None:
            executor = Sequential()
        self.executor = executor

    @property
    def ess(self):
        """Effective Sample Size (ESS) computed from normalised weights."""
        return 1 / self.executor.sum(np.square(self.normalised_weights))
