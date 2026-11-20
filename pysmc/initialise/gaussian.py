from pysmc.initialise.base import InitialiserBase
from pysmc.state import SMCState


class GaussianInitialiser(InitialiserBase):
    """Importance sampling from the initial distribution to the target.

    The particles are drawn from ``distribution``, N(0, I) by default, and weighted by
    pi(x) / q(x), so the initial state already carries an estimate of the normalising constant.
    """

    def init(self, num_particles, num_iters=0) -> SMCState:
        smc_state = self._new_state(num_particles, num_iters)
        smc_state.positions = self._draw(smc_state)
        return self._importance_weight(smc_state)
