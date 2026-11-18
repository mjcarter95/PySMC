import autograd.numpy as np

from pysmc.executor.sequential import SequentialExecutor
from pysmc.state import SMCState


def reset_weights_after_resampling(smc_state) -> SMCState:
    """Give every particle weight 1/N after resampling, keeping the normalising-constant estimate.

    The stored log weights follow the convention ``logsumexp(log_weights) = log Z_hat``. After
    resampling each particle carries an equal share of Z_hat, so
    ``log_weights = log Z_hat - log N``, and later incremental weights keep accumulating the
    estimate.
    """
    smc_state.log_weights = np.full(
        smc_state.num_particles_local,
        smc_state.log_normalising_constant - np.log(smc_state.num_particles),
    )
    smc_state.normalised_weights = np.full(
        smc_state.num_particles_local, 1 / smc_state.num_particles
    )
    return smc_state


class ResamplingBase:
    def __init__(self, resampling_threshold=0.5, executor=None, rng=None):
        if not 0.0 <= resampling_threshold <= 1.0:
            raise ValueError(
                f"resampling_threshold must be in [0, 1], got {resampling_threshold}; it is the "
                "fraction of the particle count below which the ESS triggers resampling."
            )
        if executor is None:
            executor = SequentialExecutor()
        if rng is None:
            rng = np.random.default_rng()
        self.resampling_threshold = resampling_threshold
        self.executor = executor
        self.rng = rng

    def resample_if_required(self, smc_state) -> SMCState:
        """Resample if the ESS is below ``resampling_threshold`` times the number of particles.

        Sets ``smc_state.resampled`` to whether it resampled.
        """
        resample = smc_state.ess < self.resampling_threshold * smc_state.num_particles
        if resample:
            smc_state = self._resample(smc_state)
        smc_state.resampled = bool(resample)

        return smc_state

    def _resample(self, smc_state):
        pass
