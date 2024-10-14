import autograd.numpy as np

from scipy.special import logsumexp
from pysmc.executor.sequential import SequentialExecutor
from pysmc.importance_sampling import estimate_moments


class SMCState:
    """Class to store the particles and their associated quantities."""

    def __init__(self, target, num_particles, executor=SequentialExecutor()):
        self.target = target
        self.num_particles = num_particles
        self.executor = executor
        self.num_particles_local = self.num_particles // self.executor.num_procs

        # Current state
        self.phi = 1.0
        self.recycling_constant = 1.0
        self.positions = np.empty((num_particles, target.dim))
        self.momenta = np.empty((num_particles, target.dim))
        self.log_pdfs = np.empty(num_particles)
        self.log_pdf_grads = np.empty((num_particles, target.dim))
        self.log_weights = np.empty(num_particles)
        self.log_normalising_constant = np.empty(1)
        self.normalised_weights = np.empty(num_particles)

        # Old state
        self.phi_old = 1.0
        self.positions_old = np.empty((num_particles, target.dim))
        self.momenta_old = np.empty((num_particles, target.dim))
        self.log_pdfs_old = np.empty(num_particles)
        self.log_pdf_grads_old = np.empty((num_particles, target.dim))

    @property
    def ess(self):
        """Effective Sample Size (ESS) computed from normalised weights."""
        return 1 / self.executor.sum(np.square(self.normalised_weights))

    def update_samples(self, positions, momenta):
        self.positions_old = self.positions
        self.positions = positions
        self.momenta_old = self.momenta
        self.momenta = momenta
        self.log_pdfs_old = self.log_pdfs
        self.log_pdfs = self.target.logpdf(positions)
        self.log_pdf_grads_old = self.log_pdf_grads
        self.log_pdf_grads = self.target.logpdfgrad(positions)

    def update_weights(self, log_weights, log_normalising_constant, normalised_weights):
        self.log_weights = log_weights
        self.log_normalising_constant = log_normalising_constant
        self.normalised_weights = normalised_weights


class SMCStatistics:
    def __init__(self, N, K, dim):
        self.mean_estimate = np.zeros([K, dim])
        self.recycled_mean_estimate = np.zeros([K, dim])
        self.variance_estimate = np.zeros([K, dim])
        self.recycled_variance_estimate = np.zeros([K, dim])
        self.log_likelihood = np.zeros(K)
        self.resampled = [False] * (K)
        self.ess = np.zeros(K)
        self.phi = np.zeros(K)
        self.recycling_constant = np.zeros(K)
        self.acceptance_rate = np.zeros(K)
        self.run_time = None

    def update(self, k, smc_state):
        self.mean_estimate[k], self.variance_estimate[k] = estimate_moments(smc_state.target, smc_state)
        self.ess[k] = smc_state.ess
        self.log_likelihood[k] = logsumexp(smc_state.log_weights) - np.log(smc_state.num_particles)
        self.recycling_constant[k] = smc_state.recycling_constant
        self.phi[k] = smc_state.phi
        self.acceptance_rate[k] = 1.0
        self.resampled[k] = False
