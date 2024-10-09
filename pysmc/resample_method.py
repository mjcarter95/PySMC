import autograd.numpy as np

from pysmc.state import SMCState
from pysmc.executor.sequential import SequentialExecutor


class MultinomialResample:
    def __init__(self, resampling_threshold=0.5, executor=SequentialExecutor()):
        self.resampling_threshold = resampling_threshold
        self.executor = executor

    def resample_if_required(self, smc_state):
        """Resample if the ESS is below a certain threshold."""
        if smc_state.ess < 0.5 * smc_state.num_particles:
            return self._resample(smc_state)

        return smc_state.copy()

    def _resample(self, smc_state):
        indices = np.linspace(0, smc_state.num_particles - 1, smc_state.num_particles, dtype=int)
        resampled_indices = np.random.choice(indices, size=smc_state.num_particles, replace=True, p=smc_state.normalised_weights)

        positions = smc_state.positions[resampled_indices]
        momenta = smc_state.momenta[resampled_indices]
        log_pdfs = smc_state.log_pdfs[resampled_indices]
        log_pdf_grads = smc_state.log_pdf_grads[resampled_indices]
        log_weights = np.zeros(smc_state.num_particles)
        log_normalising_constant = smc_state.log_normalising_constant
        normalised_weights = np.full(smc_state.num_particles, 1 / smc_state.num_particles)

        print("Resampled!")

        return SMCState(
            positions=positions,
            momenta=momenta,
            log_pdfs=log_pdfs,
            log_pdf_grads=log_pdf_grads,
            log_weights=log_weights,
            log_normalising_constant=log_normalising_constant,
            normalised_weights=normalised_weights,
            executor=smc_state.executor
        )
