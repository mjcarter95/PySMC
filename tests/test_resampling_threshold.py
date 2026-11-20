"""Resampling is triggered by ``resampling_threshold``, not a hardcoded 0.5."""

import numpy as np
import pytest

from pysmc.importance_sampling import normalise_weights
from pysmc.resampling.multinomial import MultinomialResampling
from pysmc.state import SMCState

NUM_PARTICLES = 100


class StandardNormal:
    dim = 2

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum(np.asarray(x) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -phi * np.asarray(x)


def state_with_ess_fraction(fraction):
    """Equal weight on round(fraction * N) particles and zero on the rest: ESS = fraction * N."""
    target = StandardNormal()
    state = SMCState(target, NUM_PARTICLES)
    state.positions = np.random.default_rng(0).normal(size=(NUM_PARTICLES, 2))
    state.momenta = np.zeros_like(state.positions)
    state.log_pdfs = target.logpdf(state.positions)
    state.log_pdf_grads = target.logpdfgrad(state.positions)
    log_w = np.full(NUM_PARTICLES, -np.inf)
    log_w[: round(fraction * NUM_PARTICLES)] = 0.0
    state.log_weights = log_w
    state.normalised_weights, state.log_normalising_constant = normalise_weights(log_w)
    return state


@pytest.mark.parametrize(
    ("threshold", "resampled"),
    [(0.5, False), (0.7, True), (0.0, False), (1.0, True)],
)
def test_resampling_threshold_is_honoured(threshold, resampled):
    state = state_with_ess_fraction(0.6)
    np.testing.assert_allclose(state.ess, 0.6 * NUM_PARTICLES)
    before = state.positions.copy()

    resampler = MultinomialResampling(resampling_threshold=threshold, rng=np.random.default_rng(1))
    state, _ = resampler.resample_if_required(state)

    did_resample = not np.array_equal(state.positions, before)
    assert did_resample == resampled


@pytest.mark.parametrize("threshold", [-0.1, 1.5])
def test_resampling_threshold_outside_unit_interval_is_rejected(threshold):
    with pytest.raises(ValueError, match="resampling_threshold"):
        MultinomialResampling(resampling_threshold=threshold)
