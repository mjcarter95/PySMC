import autograd.numpy as np
from scipy.stats import uniform

from pysmc.initialise.base import InitialiserBase
from pysmc.state import SMCState


class StandardUniform:
    """The uniform distribution on the unit hypercube [0, 1]^dim."""

    def __init__(self, dim):
        self.dim = dim

    def rvs(self, size, random_state=None):
        return uniform.rvs(size=(size, self.dim), random_state=random_state)

    def from_uniform(self, u):
        """The draws given uniforms ``u`` in (0, 1) of shape (..., dim): ``u`` itself."""
        return u

    def logpdf(self, x):
        x = np.reshape(x, (-1, self.dim))
        inside = np.all((x >= 0.0) & (x <= 1.0), axis=1)
        return np.where(inside, 0.0, -np.inf)


class UniformInitialiser(InitialiserBase):
    """Equally weighted draws from the initial distribution, U(0, 1)^dim by default.

    Used to start MCMC chains: the weights are 1/N whatever the distribution, so it only sets
    where the chains start, and the normalising-constant estimate is not meaningful.
    """

    requires_logpdf = False

    def default_distribution(self, target):
        return StandardUniform(target.dim)

    def init(self, num_particles, num_iters=0) -> SMCState:
        smc_state = self._new_state(num_particles, num_iters)
        smc_state.positions = self._draw(smc_state)
        smc_state.momenta = np.zeros_like(smc_state.positions)
        smc_state.log_pdfs = self.target.logpdf(smc_state.positions)
        if self.gradients:
            smc_state.log_pdf_grads = self.target.logpdfgrad(smc_state.positions)
        smc_state.log_weights = np.full(smc_state.num_particles_local, -np.log(num_particles))
        smc_state.log_normalising_constant = 0.0
        smc_state.normalised_weights = np.ones(smc_state.num_particles_local) / num_particles

        return smc_state
