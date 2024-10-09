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

        self._num_particles = positions.shape[0]

    @property
    def ess(self):
        """Effective Sample Size (ESS) computed from normalised weights."""
        return 1 / self.executor.sum(np.square(self.normalised_weights))

    def resample_if_required(self):
        """Resample if the ESS is below a certain threshold."""
        if self.ess < self.resampling_threshold:
            self.resample()

    def resample(self):
        indices = np.linspace(0, self.num_particles - 1, self.num_particles, dtype=int)
        resampled_indices = np.random.choice(indices, size=self.num_particles, replace=True, p=self.normalised_weights)
        self.positions = self.positions[resampled_indices]
        self.momenta = self.momenta[resampled_indices]
        self.log_pdfs = self.log_pdfs[resampled_indices]
        self.log_pdf_grads = self.log_pdf_grads[resampled_indices]
        self.log_weights = np.zeros(self.num_particles)
        self.log_normalising_constant = 0.0
        self.normalised_weights = np.full(self.num_particles, 1 / self._num_particles)
