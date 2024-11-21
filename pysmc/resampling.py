import autograd.numpy as np

from pysmc.state import SMCState
from pysmc.executor.sequential import SequentialExecutor


class MultinomialResampling:
    def __init__(self, resampling_threshold=0.5, executor=SequentialExecutor()):
        self.resampling_threshold = resampling_threshold
        self.executor = executor

    def resample_if_required(self, smc_state):
        """Resample if the ESS is below a certain threshold."""
        if smc_state.ess < 0.5 * smc_state.num_particles_local:  # TO DO: Revert to smc_state.num_particles
            return self._resample(smc_state)

        return smc_state

    def _resample(self, smc_state):
        indices = np.linspace(0, smc_state.num_particles_local - 1, smc_state.num_particles_local, dtype=int)  # TO DO: Revert to smc_state.num_particles
        resampled_indices = np.random.choice(indices, size=smc_state.num_particles_local, replace=True, p=smc_state.normalised_weights)  # TO DO: Revert to smc_state.num_particles

        smc_state.positions = smc_state.positions[resampled_indices]
        smc_state.momenta = smc_state.momenta[resampled_indices]
        smc_state.log_pdfs = smc_state.log_pdfs[resampled_indices]
        smc_state.log_pdf_grads = smc_state.log_pdf_grads[resampled_indices]
        smc_state.log_weights = np.log(np.ones(smc_state.num_particles_local)) - np.log(smc_state.num_particles_local)
        smc_state.log_normalising_constant = 1.0
        smc_state.normalised_weights = np.full(smc_state.num_particles_local, 1 / smc_state.num_particles)

        return smc_state
