import warnings

import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor
from pysmc.resampling.base import ResamplingBase
from pysmc.state import SMCState

try:
    from smccomponents.resample.mpi.ncopies import check_stability, get_ncopies
    from smccomponents.resample.mpi.redistribution import fixed_size_redistribution

    smccomponents_available = True
except ImportError:
    warnings.warn(
        "SMCComponents is not installed. Resampling will occur centrally when sampling in "
        "parallel.\nVisit https://github.com/UoL-SignalProcessingGroup/SMCComponents for "
        "installation instructions",
        stacklevel=2,
    )
    smccomponents_available = False


class MultinomialResampling(ResamplingBase):
    def _resample(self, smc_state):
        if isinstance(self.executor, SequentialExecutor):
            return self._sequential_resample(smc_state)
        else:
            return self._parallel_resample(smc_state)

    def _sequential_resample(self, smc_state):
        indices = np.linspace(0, smc_state.num_particles - 1, smc_state.num_particles, dtype=int)
        resampled_indices = self.rng.choice(
            indices, size=smc_state.num_particles, replace=True, p=smc_state.normalised_weights
        )

        smc_state.positions = smc_state.positions[resampled_indices]
        smc_state.momenta = smc_state.momenta[resampled_indices]
        smc_state.log_pdfs = smc_state.log_pdfs[resampled_indices]
        smc_state.log_pdf_grads = smc_state.log_pdf_grads[resampled_indices]
        smc_state.log_weights = np.log(np.ones(smc_state.num_particles_local)) - np.log(
            smc_state.num_particles
        )
        smc_state.log_normalising_constant = 1.0
        smc_state.normalised_weights = np.full(
            smc_state.num_particles_local, 1 / smc_state.num_particles
        )

        return smc_state

    def _parallel_resample(self, smc_state):
        """TO DO: Tidy up this function."""

        if smccomponents_available:
            # Resample all the particles
            n_copies = get_ncopies(
                smc_state.normalised_weights, smc_state.num_particles, self.executor.comm, self.rng
            )
            n_copies = check_stability(
                n_copies, smc_state.num_particles, smc_state.num_particles_local, self.executor.comm
            )

            # Redistribute the resampled particles
            x_new = fixed_size_redistribution(smc_state.positions, n_copies)
            momenta = fixed_size_redistribution(smc_state.momenta, n_copies)

            # Update SMCState
            smc_state.positions = x_new
            smc_state.momenta = momenta
        else:
            # Resample centrally if smccomponents is not available
            all_smc_state = SMCState(
                target=smc_state.target,
                num_particles=smc_state.num_particles,
                executor=self.executor,
            )

            # Force all_smc_state to have correct shape
            all_smc_state.positions = np.empty((smc_state.num_particles, smc_state.target.dim))
            all_smc_state.normalised_weights = np.empty(smc_state.num_particles)
            all_smc_state.log_pdfs = np.empty(smc_state.num_particles)
            all_smc_state.log_pdf_grads = np.empty((smc_state.num_particles, smc_state.target.dim))
            all_smc_state.momenta = np.empty((smc_state.num_particles, smc_state.target.dim))

            # Gather particles and weights to the root process
            self.executor.comm.Gather(smc_state.positions, all_smc_state.positions, root=0)
            self.executor.comm.Gather(
                smc_state.normalised_weights, all_smc_state.normalised_weights, root=0
            )
            self.executor.comm.Gather(smc_state.momenta, all_smc_state.momenta, root=0)

            # Resample all the particles in the root process
            if self.executor.rank == 0:
                all_smc_state = self._sequential_resample(all_smc_state)

            # Redistributed the resampled particles
            self.executor.comm.Scatter(all_smc_state.positions, smc_state.positions)
            self.executor.comm.Scatter(all_smc_state.momenta, smc_state.momenta)

        # Update SMCState
        smc_state.log_pdfs = smc_state.target.logpdf(smc_state.positions, phi=smc_state.phi)
        smc_state.log_pdf_grads = smc_state.target.logpdfgrad(
            smc_state.positions, phi=smc_state.phi
        )

        # Set weights
        smc_state.log_weights = np.log(np.ones(smc_state.num_particles_local)) - np.log(
            smc_state.num_particles
        )
        smc_state.log_normalising_constant = 1.0
        smc_state.normalised_weights = np.full(
            smc_state.num_particles_local, 1 / smc_state.num_particles
        )

        return smc_state
