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
            n_copies = get_ncopies(smc_state.normalised_weights, smc_state.num_particles, self.executor.comm, rng)
            n_copies = check_stability(n_copies, smc_state.num_particles, smc_state.num_particles_local, self.executor.comm)

            x_new = fixed_size_redistribution(smc_state.positions, n_copies)
            p_new = fixed_size_redistribution(smc_state.momenta, n_copies)
            log_pdf_new = fixed_size_redistribution(smc_state.log_pdfs.reshape(-1, 1), n_copies).flatten()
            log_pdf_grad_new = fixed_size_redistribution(smc_state.log_pdf_grads, n_copies)

            smc_state.positions = x_new
            smc_state.momenta = p_new
            smc_state.log_pdfs = log_pdf_new
            smc_state.log_pdf_grads = log_pdf_grad_new
        else:
            # Resample centrally if smccomponents is not available
            all_smc_state = SMCState(
                target=smc_state.target,
                num_particles=smc_state.num_particles,
                executor=self.executor
            )
            self.executor.comm.Allgather(smc_state.positions, all_smc_state.positions)
            self.executor.comm.Allgather(smc_state.momenta, all_smc_state.momenta)
            self.executor.comm.Allgather(smc_state.log_pdfs, all_smc_state.log_pdfs)
            self.executor.comm.Allgather(smc_state.log_pdf_grads, all_smc_state.log_pdf_grads)
            self.executor.comm.Allgather(smc_state.normalised_weights, all_smc_state.normalised_weights)

            # Resample all the particles in the root process
            if self.executor.rank == 0:
                all_smc_state = self._sequential_resample(all_smc_state)

            # Scatter the resampled particles to all the processes
            self.executor.comm.Scatter(all_smc_state.positions, smc_state.positions)
            self.executor.comm.Scatter(all_smc_state.momenta, smc_state.momenta)
            self.executor.comm.Scatter(all_smc_state.log_pdfs, smc_state.log_pdfs)
            self.executor.comm.Scatter(all_smc_state.log_pdf_grads, smc_state.log_pdf_grads)

        # Set weights
        smc_state.log_weights = np.log(np.ones(smc_state.num_particles_local)) - np.log(smc_state.num_particles)
        smc_state.log_normalising_constant = 1.0

        return smc_state