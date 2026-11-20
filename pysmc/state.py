import copy

import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor


def check_num_particles(num_particles, executor=None, name="num_particles"):
    """Raise a ValueError unless ``num_particles`` can be split across the executor's processes.

    It must be a positive integer. Under MPI it must also be a power of two, which the
    distributed resampling requires, and divide evenly across the processes, so every process
    holds the same number of particles.
    """
    num_procs = 1 if executor is None else executor.num_procs
    if isinstance(num_particles, bool) or not isinstance(num_particles, (int, np.integer)):
        raise ValueError(f"{name} must be a positive integer, got {num_particles!r}.")
    if num_particles < 1:
        raise ValueError(f"{name} must be a positive integer, got {num_particles}.")
    if num_procs > 1:
        if num_particles & (num_particles - 1) != 0:
            raise ValueError(
                f"{name} must be a power of two when running on {num_procs} processes, "
                f"got {num_particles}."
            )
        if num_particles % num_procs != 0:
            raise ValueError(
                f"{name} must be a multiple of the number of processes ({num_procs}), "
                f"got {num_particles}."
            )


class SMCState:
    """The particles of an SMC run and their associated quantities.

    **Temperature convention.** ``phi`` is the temperature of the target the particles are
    weighted for, and ``phi_old`` that of the previous iteration. Both default to 1, and
    ``phi = 1`` means the full, untempered target (see :class:`~pysmc.target.base.TargetBase`).
    The fixed-target samplers never change them, so every target evaluation there is at
    ``phi = 1``. The weight update relies on this: when ``phi == phi_old`` the asymptotic
    L-kernel leaves the weights unchanged. Only the tempered sampler moves ``phi`` from its
    first temperature up to 1.
    """

    def __init__(self, target, num_particles, executor=None):
        if executor is None:
            executor = SequentialExecutor()
        check_num_particles(num_particles, executor)
        self.target = target
        self.num_particles = num_particles
        self.num_iters = 0
        self.executor = executor
        self.num_particles_local = self.num_particles // self.executor.num_procs

        # Current state
        self.k = 0
        self.phi = 1.0
        self.recycling_constant = 1.0
        self.positions = np.empty((self.num_particles_local, target.dim))
        self.momenta = np.empty((self.num_particles_local, target.dim))
        self.log_pdfs = np.empty(self.num_particles_local)
        self.log_pdf_grads = np.empty((self.num_particles_local, target.dim))
        self.log_weights = np.empty(self.num_particles_local)
        self.log_normalising_constant = 0.0
        self.normalised_weights = np.empty(self.num_particles_local)

        # Old state
        self.phi_old = 1.0
        self.positions_old = np.empty((self.num_particles_local, target.dim))
        self.momenta_old = np.empty((self.num_particles_local, target.dim))
        self.log_pdfs_old = np.empty(self.num_particles_local)
        self.log_pdf_grads_old = np.empty((self.num_particles_local, target.dim))
        self.normalised_weights_old = np.empty(self.num_particles_local)

        # Diagnostics of the latest iteration. The proposal sets ``acceptance_rate``, the
        # probability that each particle's move was taken (1 for proposals with no accept/reject
        # step). Whatever resamples the particles sets ``resampled`` at every iteration.
        self.acceptance_rate = np.ones(self.num_particles_local)
        self.resampled = False

    @property
    def ess(self):
        """Effective Sample Size (ESS) computed from normalised weights."""
        return 1 / self.executor.reduce(np.sum(np.square(self.normalised_weights)))

    def update_samples(self, positions, momenta):
        self.positions_old = self.positions
        self.positions = positions
        self.momenta_old = self.momenta
        self.momenta = momenta
        self.log_pdfs_old = self.log_pdfs
        self.log_pdfs = self.target.logpdf(positions, phi=self.phi)
        self.log_pdf_grads_old = self.log_pdf_grads
        self.log_pdf_grads = self.target.logpdfgrad(positions, phi=self.phi)

    def update_weights(self, log_weights, log_normalising_constant, normalised_weights):
        self.log_weights = log_weights
        self.log_normalising_constant = log_normalising_constant
        self.normalised_weights_old = self.normalised_weights
        self.normalised_weights = normalised_weights

    def copy(self):
        """Return a snapshot of the state that does not share any arrays with it.

        Every NumPy array attribute is copied, so changing this state in place afterwards
        leaves the snapshot unchanged. ``target`` and ``executor`` are kept shared rather than
        deep-copied: the target may wrap a compiled model and the executor an MPI communicator.
        """
        new = copy.copy(self)
        for name, value in vars(self).items():
            if isinstance(value, np.ndarray):
                setattr(new, name, value.copy())
        return new
