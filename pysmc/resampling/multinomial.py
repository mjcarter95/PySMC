import autograd.numpy as np

from pysmc.state import SMCState
from pysmc.resampling.base import BaseResampling
from pysmc.executor.sequential import SequentialExecutor

try:
    from smccomponents.resample.mpi.redistribution import fixed_size_redistribution
    from smccomponents.resample.mpi.ncopies import get_ncopies, check_stability
    smccomponents_available = True
except ImportError:
    smccomponents_available = False
    pass


class MultinomialResampling(BaseResampling):
    def _resample(self, smc_state):
        if isinstance(self.executor, SequentialExecutor):
            return self._sequential_resample(smc_state)
        else:
            return self._parallel_resample(smc_state)

    def _sequential_resample(self, smc_state):
        indices = np.linspace(0, smc_state.num_particles - 1, smc_state.num_particles, dtype=int)
        resampled_indices = np.random.choice(indices, size=smc_state.num_particles, replace=True, p=smc_state.normalised_weights)

        smc_state.positions = smc_state.positions[resampled_indices]
        smc_state.momenta = smc_state.momenta[resampled_indices]
        smc_state.log_pdfs = smc_state.log_pdfs[resampled_indices]
        smc_state.log_pdf_grads = smc_state.log_pdf_grads[resampled_indices]
        smc_state.log_weights = np.log(np.ones(smc_state.num_particles_local)) - np.log(smc_state.num_particles_local)
        smc_state.log_normalising_constant = 1.0
        smc_state.normalised_weights = np.full(smc_state.num_particles_local, 1 / smc_state.num_particles)

        return smc_state

    def _parallel_resample(self, smc_state):
        """ TO DO: Tidy up this function.
        """
        if smccomponents_available:
            # Resample using smccomponents
            rng=np.random.default_rng()

            # Resample all the particles
            n_copies = get_ncopies(smc_state.normalised_weights, smc_state.num_particles, self.executor.comm, rng)
            n_copies = check_stability(n_copies, smc_state.num_particles, smc_state.num_particles_local, self.executor.comm)

            # Redistribute the resampled particles
            x_new = fixed_size_redistribution(smc_state.positions, n_copies)

            # Update SMCState
            smc_state.positions = x_new
            smc_state.log_pdfs = smc_state.target.log_pdf(x_new, phi=smc_state.phi)
            smc_state.log_pdf_grads = smc_state.target.log_pdf_grad(x_new, phi=smc_state.phi)
        else:
            # Resample centrally if smccomponents is not available
            all_smc_state = SMCState(
                target=smc_state.target,
                num_particles=smc_state.num_particles,
                executor=self.executor
            )
            self.executor.comm.Allgather(smc_state.positions, all_smc_state.positions)


            # Resample all the particles in the root process
            if self.executor.rank == 0:
                all_smc_state = self._sequential_resample(all_smc_state)

            # Redistributed the resampled particles
            self.executor.comm.Scatter(all_smc_state.positions, smc_state.positions)

            # Update SMCState
            smc_state.log_pdfs = smc_state.target.log_pdf(x_new, phi=smc_state.phi)
            smc_state.log_pdf_grads = smc_state.target.log_pdf_grad(x_new, phi=smc_state.phi)

        # Set weights
        smc_state.log_weights = np.log(np.ones(smc_state.num_particles_local)) - np.log(smc_state.num_particles)
        smc_state.log_normalising_constant = 1.0

        return smc_state