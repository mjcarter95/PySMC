"""One resampler moves the particles together with any other per-particle arrays (#102)."""

import numpy as np
import pytest

import pysmc
from pysmc.importance_sampling import normalise_weights
from pysmc.resampling.base import pack, unpack
from pysmc.resampling.multinomial import MultinomialResampling
from pysmc.state import SMCState

DIM, N = 2, 64


class CountingTarget:
    """N(0, I) target that counts its evaluations."""

    dim = DIM
    calls = 0

    def logpdf(self, x, phi=1.0):
        CountingTarget.calls += 1
        return -0.5 * np.sum(np.asarray(x) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        CountingTarget.calls += 1
        return -np.asarray(x)


def weighted_state(seed=0):
    rng = np.random.default_rng(seed)
    target = CountingTarget()
    state = SMCState(target, N)
    state.positions = rng.normal(size=(N, DIM))
    state.momenta = rng.normal(size=(N, DIM))
    state.log_pdfs = target.logpdf(state.positions)
    state.log_pdf_grads = target.logpdfgrad(state.positions)
    state.log_weights = 2.0 * rng.normal(size=N)
    state.normalised_weights, state.log_normalising_constant = normalise_weights(state.log_weights)
    return state


def labels(state):
    """Per-particle arrays that are functions of each particle's position."""
    one_d = 10.0 * state.positions[:, 0] + 3.0
    two_d = np.column_stack([state.positions[:, 1], -state.positions[:, 1], np.ones(N)])
    return one_d, two_d


def test_extra_arrays_move_with_their_particles():
    state = weighted_state()
    before = state.positions.copy()
    one_d, two_d = labels(state)

    state, (one_d, two_d) = MultinomialResampling(rng=np.random.default_rng(1)).resample(
        state, one_d, two_d
    )

    assert not np.array_equal(state.positions, before)  # it did resample
    expected_one_d, expected_two_d = labels(state)
    np.testing.assert_array_equal(one_d, expected_one_d)
    np.testing.assert_array_equal(two_d, expected_two_d)
    assert one_d.shape == (N,) and two_d.shape == (N, 3)


def test_log_densities_move_with_the_particles_without_evaluating_the_target():
    state = weighted_state()
    CountingTarget.calls = 0

    state, _ = MultinomialResampling(rng=np.random.default_rng(1)).resample(state)

    assert CountingTarget.calls == 0
    target = CountingTarget()
    np.testing.assert_array_equal(state.log_pdfs, target.logpdf(state.positions))
    np.testing.assert_array_equal(state.log_pdf_grads, target.logpdfgrad(state.positions))


def test_resample_if_required_returns_extra_arrays_unchanged_when_not_resampling():
    state = weighted_state()
    extra = np.arange(N, dtype=float)
    state, (same,) = MultinomialResampling(resampling_threshold=0.0).resample_if_required(
        state, extra
    )
    assert same is extra
    assert state.resampled is False


def test_extra_array_with_the_wrong_length_raises():
    with pytest.raises(ValueError, match="first axis must be this process's 64 particles"):
        MultinomialResampling().resample(weighted_state(), np.zeros(N - 1))


def test_pack_and_unpack_round_trip():
    rng = np.random.default_rng(0)
    fields = [rng.normal(size=(5, 2)), rng.normal(size=5), rng.normal(size=(5, 2, 3))]
    matrix = pack(fields, 5)
    assert matrix.shape == (5, 2 + 1 + 6)
    for original, restored in zip(fields, unpack(matrix, fields), strict=True):
        np.testing.assert_array_equal(original, restored)


class ShiftedNormal:
    """N(3, I): far from the N(0, I) initial particles, so the warm-up resamples."""

    dim = DIM

    def logpdf(self, x, phi=1.0):
        return -0.5 * phi * np.sum((np.asarray(x) - 3.0) ** 2, axis=-1)

    def logpdfgrad(self, x, phi=1.0):
        return -phi * (np.asarray(x) - 3.0)


@pytest.mark.parametrize("threshold", [0.0, 0.5, 0.9])
def test_adaptive_warm_up_honours_the_resampling_threshold(threshold):
    # The warm-up used to resample below a hard-coded ESS of N / 2, whatever the threshold. As in
    # the main sampler, resampled[k + 1] records whether the particles were resampled after the
    # estimates at iteration k, which is when ess[k] < threshold * N.
    sampler = pysmc.AdaptiveSMCSampler(ShiftedNormal(), seed=0, resampling_threshold=threshold)
    assert sampler.adaption.resample_method.resampling_threshold == threshold
    _, stats = sampler.run(N, 2)
    k = stats.adaption_K
    assert not stats.resampled[0]
    np.testing.assert_array_equal(stats.resampled[1:k], stats.ess[: k - 1] < threshold * N)
    if threshold == 0.9:
        # Some iteration resampled that the old hard-coded N / 2 would not have.
        assert np.any((stats.ess[: k - 1] >= 0.5 * N) & stats.resampled[1:k])
