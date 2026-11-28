"""One resampler moves the particles together with any other per-particle arrays (#102)."""

import numpy as np
import pytest

import pysmc
from pysmc.importance_sampling import normalise_weights
from pysmc.resampling.base import pack, unpack
from pysmc.resampling.systematic import SystematicResampling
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

    state, (one_d, two_d) = SystematicResampling(rng=np.random.default_rng(1)).resample(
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

    state, _ = SystematicResampling(rng=np.random.default_rng(1)).resample(state)

    assert CountingTarget.calls == 0
    target = CountingTarget()
    np.testing.assert_array_equal(state.log_pdfs, target.logpdf(state.positions))
    np.testing.assert_array_equal(state.log_pdf_grads, target.logpdfgrad(state.positions))


def test_resample_if_required_returns_extra_arrays_unchanged_when_not_resampling():
    state = weighted_state()
    extra = np.arange(N, dtype=float)
    state, (same,) = SystematicResampling(resampling_threshold=0.0).resample_if_required(
        state, extra
    )
    assert same is extra
    assert state.resampled is False


def test_extra_array_with_the_wrong_length_raises():
    with pytest.raises(ValueError, match="first axis must be this process's 64 particles"):
        SystematicResampling().resample(weighted_state(), np.zeros(N - 1))


def test_pack_and_unpack_round_trip():
    rng = np.random.default_rng(0)
    arrays = [rng.normal(size=(5, 2)), rng.normal(size=5), rng.normal(size=(5, 2, 3))]
    matrix = pack(arrays, 5)
    assert matrix.shape == (5, 2 + 1 + 6)
    for original, restored in zip(arrays, unpack(matrix, arrays), strict=True):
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


# --- The resampling threshold -----------------------------------------------------------------

# ESS = 0.6 N exactly needs 0.6 N to be a whole number of particles
NUM_PARTICLES = 100


def state_with_ess_fraction(fraction):
    """Equal weight on round(fraction * N) particles and zero on the rest: ESS = fraction * N."""
    target = CountingTarget()
    state = SMCState(target, NUM_PARTICLES)
    state.positions = np.random.default_rng(0).normal(size=(NUM_PARTICLES, DIM))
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

    resampler = SystematicResampling(resampling_threshold=threshold, rng=np.random.default_rng(1))
    state, _ = resampler.resample_if_required(state)

    did_resample = not np.array_equal(state.positions, before)
    assert did_resample == resampled


@pytest.mark.parametrize("threshold", [-0.1, 1.5])
def test_resampling_threshold_outside_unit_interval_is_rejected(threshold):
    with pytest.raises(ValueError, match="resampling_threshold"):
        SystematicResampling(resampling_threshold=threshold)


# --- Systematic copy counts ---------------------------------------------------------------------


def reference_systematic(weights, u):
    """Textbook systematic resampling in floating point: points (j + u) / N against the CDF."""
    n = len(weights)
    cdf = np.cumsum(weights)
    points = (np.arange(n) + u) / n
    ancestors = np.minimum(np.searchsorted(cdf, points, side="right"), n - 1)
    return np.bincount(ancestors, minlength=n)


@pytest.mark.parametrize("n", [1, 2, 7, 64, 1000])
def test_systematic_copies_sum_to_n_and_match_the_float_reference(n):
    from pysmc.executor.sequential import SequentialExecutor
    from pysmc.resampling.systematic import systematic_copies

    rng = np.random.default_rng(n)
    for _ in range(50):
        w = rng.dirichlet(np.full(n, 0.5))
        u = rng.uniform()
        copies = systematic_copies(w, u, n, SequentialExecutor())
        assert copies.dtype == np.int64 and copies.sum() == n and np.all(copies >= 0)
        # Systematic: each particle gets floor(N w) or ceil(N w) copies
        assert np.all(np.abs(copies - n * w) < 1 + 1e-9)
        # The integer counts are the float ones, up to points that land within rounding of a
        # boundary (the two place the shared offset slightly differently)
        assert np.abs(copies - reference_systematic(w, 1 - u)).sum() <= 2


def test_systematic_copies_are_unbiased():
    from pysmc.executor.sequential import SequentialExecutor
    from pysmc.resampling.systematic import systematic_copies

    rng = np.random.default_rng(0)
    w = rng.dirichlet(np.ones(10))
    mean = np.mean(
        [systematic_copies(w, u, 10, SequentialExecutor()) for u in rng.uniform(size=20000)],
        axis=0,
    )
    np.testing.assert_allclose(mean, 10 * w, atol=0.02)


def test_systematic_resampling_keeps_copies_of_an_ancestor_together():
    state = weighted_state()
    state.positions[:, 0] = np.arange(N)  # each particle's own index
    state, _ = SystematicResampling(rng=1).resample(state)
    ancestors = state.positions[:, 0]
    assert np.all(np.diff(ancestors) >= 0)
