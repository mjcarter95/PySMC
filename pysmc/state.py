import autograd.numpy as np

from scipy.special import logsumexp
from pysmc.executor.sequential import SequentialExecutor


class SMCState:
    """Class to store the particles and their associated quantities."""

    def __init__(self, positions, momenta, log_pdfs, log_pdf_grads, log_weights, log_normalising_constant, normalised_weights, executor=SequentialExecutor()):
        self.positions = positions
        self.momenta = momenta
        self.log_pdfs = log_pdfs
        self.log_pdf_grads = log_pdf_grads
        self.log_weights = log_weights
        self.log_normalising_constant = log_normalising_constant
        self.normalised_weights = normalised_weights
        self.executor = executor

        self._phi = 1.0
        self._num_particles = positions.shape[0]

    @property
    def ess(self):
        """Effective Sample Size (ESS) computed from normalised weights."""
        return 1 / self.executor.sum(np.square(self.normalised_weights))

    @property
    def num_particles(self):
        return self._num_particles

    def update_samples(self, target, positions, momenta):
        self.positions = positions
        self.momenta = momenta
        self.log_pdfs = target.logpdf(positions)
        self.log_pdf_grads = target.logpdfgrad(positions)

    def update_weights(self, log_weights, log_normalising_constant, normalised_weights):
        self.log_weights = log_weights
        self.log_normalising_constant = log_normalising_constant
        self.normalised_weights = normalised_weights

    def copy(self):
        return SMCState(
            positions=self.positions.copy(),
            momenta=self.momenta.copy(),
            log_pdfs=self.log_pdfs.copy(),
            log_pdf_grads=self.log_pdf_grads.copy(),
            log_weights=self.log_weights.copy(),
            log_normalising_constant=self.log_normalising_constant,
            normalised_weights=self.normalised_weights.copy(),
            executor=self.executor
       )
