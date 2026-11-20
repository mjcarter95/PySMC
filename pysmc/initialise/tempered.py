from pysmc.initialise.base import InitialiserBase
from pysmc.state import SMCState
from pysmc.tempering import LinearTempering


class TemperedInitialiser(InitialiserBase):
    """Importance sampling from the initial distribution to the first tempered target.

    The particles are drawn from ``distribution``, N(0, I) by default, the tempering scheme sets
    the first temperature phi_1, and the particles are weighted by pi_{phi_1}(x) / q(x). Passing
    the prior as ``distribution`` starts the run from the tempering path's starting point, which
    avoids degenerate initial weights when the prior is much wider than N(0, I).

    Args:
        tempering: Tempering scheme of the sampler. Defaults to linear tempering.
    """

    def __init__(
        self, target, distribution=None, executor=None, rng=None, *, tempering=None, gradients=True
    ):
        super().__init__(target, distribution, executor, rng, gradients=gradients)
        if tempering is None:
            tempering = LinearTempering()
        self.tempering = tempering

    def init(self, num_particles, num_iters=0) -> SMCState:
        smc_state = self._new_state(num_particles, num_iters)
        smc_state.phi_old, smc_state.phi = 0.0, 0.0
        smc_state.positions = self._draw(smc_state)
        smc_state.log_pdfs = self.target.logpdf(smc_state.positions, phi=0.0)
        smc_state = self.tempering.calculate_phi(smc_state)
        return self._importance_weight(smc_state, phi=smc_state.phi)
