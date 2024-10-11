import autograd.numpy as np

from scipy.special import logsumexp
from pysmc.executor.sequential import SequentialExecutor


class SMCState:
    """Class to store the particles and their associated quantities."""

    def __init__(self, target, num_particles, executor=SequentialExecutor()):
        self.target = target
        self.num_particles = num_particles
        self.executor = executor
        self.num_particles_local = self.num_particles // self.executor.num_procs

        # Current and old state attributes
        self._positions = np.empty((num_particles, target.dim))
        self._positions_old = np.empty((num_particles, target.dim))
        self._momenta = np.empty((num_particles, target.dim))
        self._momenta_old = np.empty((num_particles, target.dim))
        self._log_pdfs = np.empty(num_particles)
        self._log_pdfs_old = np.empty(num_particles)
        self._log_pdf_grads = np.empty((num_particles, target.dim))
        self._log_pdf_grads_old = np.empty((num_particles, target.dim))
        self._log_weights = np.empty(num_particles)
        self._log_normalising_constant = np.empty(1)
        self._normalised_weights = np.empty(num_particles)
        self._phi = 1.0
        self._phi_old = 1.0

    @property
    def positions(self):
        return self._positions

    @property
    def positions_old(self):
        return self._positions_old

    @positions.setter
    def positions(self, value):
        self._positions_old = self._positions
        self._positions = value

    @property
    def momenta(self):
        return self._momenta

    @property
    def momenta_old(self):
        return self._momenta_old

    @momenta.setter
    def momenta(self, value):
        self._momenta_old = self._momenta
        self._momenta = value

    @property
    def log_pdfs(self):
        return self._log_pdfs

    @property
    def log_pdfs_old(self):
        return self._log_pdfs_old

    @log_pdfs.setter
    def log_pdfs(self, value):
        self._log_pdfs_old = self._log_pdfs
        self._log_pdfs = value

    @property
    def log_pdf_grads(self):
        return self._log_pdf_grads

    @property
    def log_pdf_grads_old(self):
        return self._log_pdf_grads_old

    @log_pdf_grads.setter
    def log_pdf_grads(self, value):
        self._log_pdf_grads_old = self._log_pdf_grads
        self._log_pdf_grads = value

    @property
    def log_weights(self):
        return self._log_weights

    @log_weights.setter
    def log_weights(self, value):
        self._log_weights = value

    @property
    def log_normalising_constant(self):
        return self._log_normalising_constant

    @log_normalising_constant.setter
    def log_normalising_constant(self, value):
        self._log_normalising_constant = value

    @property
    def normalised_weights(self):
        return self._normalised_weights

    @normalised_weights.setter
    def normalised_weights(self, value):
        self._normalised_weights = value

    @property
    def phi(self):
        return self._phi
    
    @property
    def phi_old(self):
        return self._phi_old
    
    @phi.setter
    def phi(self, value):
        self._phi_old = self._phi
        self._phi = value

    @property
    def ess(self):
        """Effective Sample Size (ESS) computed from normalised weights."""
        return 1 / self.executor.sum(np.square(self.normalised_weights))

    def update_samples(self, target, positions, momenta):
        self.positions = positions
        self.momenta = momenta
        self.log_pdfs = target.logpdf(positions)
        self.log_pdf_grads = target.logpdfgrad(positions)

    def update_weights(self, log_weights, log_normalising_constant, normalised_weights):
        self.log_weights = log_weights
        self.log_normalising_constant = log_normalising_constant
        self.normalised_weights = normalised_weights
