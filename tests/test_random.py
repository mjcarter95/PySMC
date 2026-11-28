"""Keyed Philox random numbers: known answers, distributions, and independence of the batch."""

import numpy as np
import pytest
from scipy import stats

from pysmc.random import FIRST_USER_SITE, POPULATION_ID, ParticleRandom, Site, philox4x32

# Known-answer vectors of Philox4x32-10, from the Random123 distribution (kat_vectors).
KNOWN_ANSWERS = [
    ((0, 0, 0, 0), (0, 0), (0x6627E8D5, 0xE169C58D, 0xBC57AC4C, 0x9B00DBD8)),
    (
        (0xFFFFFFFF,) * 4,
        (0xFFFFFFFF,) * 2,
        (0x408F276D, 0x41C83B0E, 0xA20BC7C6, 0x6D5451FD),
    ),
    (
        (0x243F6A88, 0x85A308D3, 0x13198A2E, 0x03707344),
        (0xA4093822, 0x299F31D0),
        (0xD16CFE09, 0x94FDCCEB, 0x5001E420, 0x24126EA1),
    ),
]

N = 20_000
IDS = np.arange(N)


@pytest.mark.parametrize(("counter", "key", "expected"), KNOWN_ANSWERS)
def test_philox_known_answers(counter, key, expected):
    out = philox4x32(np.array([counter]), key)
    assert out.dtype == np.uint32
    assert tuple(int(w) for w in out[0]) == expected


def test_philox_is_vectorised_over_counters():
    counters = np.array([c for c, _, _ in KNOWN_ANSWERS[:1]] * 3 + [(1, 2, 3, 4)])
    out = philox4x32(counters, (0, 0))
    assert out.shape == (4, 4)
    assert tuple(int(w) for w in out[0]) == KNOWN_ANSWERS[0][2]
    np.testing.assert_array_equal(out[0], out[2])
    assert not np.array_equal(out[0], out[3])


def test_uniform_distribution():
    u = ParticleRandom(1).uniform(IDS, 3, Site.ACCEPT)
    assert u.shape == (N,) and np.all((u > 0) & (u < 1))
    assert stats.kstest(u, "uniform").pvalue > 1e-3
    assert abs(u.mean() - 0.5) < 5 / np.sqrt(12 * N)


def test_normal_distribution():
    z = ParticleRandom(2).normal(IDS, 0, Site.MOMENTUM, size=(3,))
    assert z.shape == (N, 3)
    for column in z.T:
        assert stats.kstest(column, "norm").pvalue > 1e-3
    np.testing.assert_allclose(np.cov(z, rowvar=False), np.eye(3), atol=0.05)


def test_exponential_distribution():
    e = ParticleRandom(3).exponential(IDS, 0, Site.NUTS_SLICE)
    assert np.all(e > 0)
    assert stats.kstest(e, "expon").pvalue > 1e-3


@pytest.mark.parametrize(("low", "high"), [(0, 2), (-1, 2), (1, 11), (0, 2**32)])
def test_integers_distribution(low, high):
    x = ParticleRandom(4).integers(IDS, 0, Site.NUM_STEPS, low, high)
    assert x.dtype == np.int64 and x.min() >= low and x.max() < high
    if high - low <= 10:
        counts = np.bincount(x - low, minlength=high - low)
        assert stats.chisquare(counts).pvalue > 1e-3
    else:
        assert stats.kstest((x - low) / (high - low), "uniform").pvalue > 1e-3


@pytest.mark.parametrize("a", [-2.0, 0.0, 1.5, 12.0])
def test_truncated_normal_distribution(a):
    loc, scale = 0.3, 2.0
    x = ParticleRandom(5).truncated_normal(
        IDS, 0, Site.FT_STEP_PERTURB, loc, scale, loc + a * scale
    )
    assert np.all(x >= loc + a * scale)
    assert np.all(np.isfinite(x))
    assert stats.kstest(x, stats.truncnorm(a, np.inf, loc=loc, scale=scale).cdf).pvalue > 1e-3


def test_truncated_normal_takes_per_particle_parameters():
    rand = ParticleRandom(5)
    loc = np.linspace(0.1, 1.0, 10)
    x = rand.truncated_normal(np.arange(10), 0, Site.FT_STEP_PERTURB, loc, 0.1 * loc, 0.0)
    assert x.shape == (10,) and np.all(x >= 0)
    single = rand.truncated_normal([7], 0, Site.FT_STEP_PERTURB, loc[7], 0.1 * loc[7], 0.0)
    assert x[7] == single[0]


def test_a_draw_does_not_depend_on_the_batch():
    rand = ParticleRandom(6)
    ids = np.arange(64)
    mask = np.random.default_rng(0).random(64) < 0.3
    for method in (rand.uniform, rand.normal, rand.exponential):
        full = method(ids, 7, Site.NUTS_DIRECTION, sub=3, size=(5,))
        np.testing.assert_array_equal(
            full[mask], method(ids[mask], 7, Site.NUTS_DIRECTION, 3, (5,))
        )
        np.testing.assert_array_equal(
            full[::-1], method(ids[::-1], 7, Site.NUTS_DIRECTION, 3, (5,))
        )
    # The same particles split into two "processes" give the same draws.
    whole = rand.normal(ids, 1, Site.MOMENTUM, size=(4,))
    halves = [rand.normal(part, 1, Site.MOMENTUM, size=(4,)) for part in np.split(ids, 2)]
    np.testing.assert_array_equal(whole, np.concatenate(halves))


def test_per_id_sub_matches_scalar_sub():
    rand = ParticleRandom(7)
    ids = np.arange(10)
    depth = np.array([0, 1, 2, 0, 1, 2, 3, 3, 0, 1])
    together = rand.uniform(ids, 2, Site.NUTS_DIRECTION, sub=depth)
    for d in np.unique(depth):
        np.testing.assert_array_equal(
            together[depth == d], rand.uniform(ids[depth == d], 2, Site.NUTS_DIRECTION, sub=d)
        )


def test_a_longer_draw_extends_a_shorter_one():
    rand = ParticleRandom(8)
    short = rand.normal(IDS[:50], 0, Site.MOMENTUM, size=(3,))
    long = rand.normal(IDS[:50], 0, Site.MOMENTUM, size=(10,))
    np.testing.assert_array_equal(short, long[:, :3])


def test_streams_do_not_collide():
    rand = ParticleRandom(9)
    ids = np.arange(64)
    words = []
    for k in range(4):
        for site in (Site.MOMENTUM, Site.ACCEPT, Site.NUTS_DIRECTION):
            for sub in range(4):
                w = rand.words(ids, k, site, sub, num_words=4).astype(np.uint64)
                words.append((w[:, 0] << np.uint64(32)) | w[:, 1])
    words = np.concatenate(words)
    assert len(np.unique(words)) == len(words)  # 3072 64-bit values, none repeated


def test_neighbouring_streams_are_uncorrelated():
    rand = ParticleRandom(10)
    base = rand.normal(IDS, 5, Site.MOMENTUM, sub=0)
    neighbours = [
        rand.normal(IDS + 1, 5, Site.MOMENTUM, sub=0),
        rand.normal(IDS, 6, Site.MOMENTUM, sub=0),
        rand.normal(IDS, 5, Site.MOMENTUM, sub=1),
        rand.normal(IDS, 5, Site.STEP_JITTER, sub=0),
        ParticleRandom(11).normal(IDS, 5, Site.MOMENTUM, sub=0),
    ]
    for other in neighbours:
        assert abs(np.corrcoef(base, other)[0, 1]) < 5 / np.sqrt(N)


def test_seed_selects_the_stream():
    a = ParticleRandom(12).uniform(IDS[:8], 0, Site.ACCEPT)
    np.testing.assert_array_equal(a, ParticleRandom(12).uniform(IDS[:8], 0, Site.ACCEPT))
    assert not np.array_equal(a, ParticleRandom(13).uniform(IDS[:8], 0, Site.ACCEPT))
    big = ParticleRandom(2**64 - 1)  # every 64-bit seed is usable
    assert big.uniform([0], 0, Site.ACCEPT).shape == (1,)
    fresh = ParticleRandom()
    assert 0 <= fresh.seed < 2**64
    np.testing.assert_array_equal(
        fresh.uniform(IDS[:8], 0, Site.ACCEPT),
        ParticleRandom(fresh.seed).uniform(IDS[:8], 0, Site.ACCEPT),
    )


def test_population_draws_are_the_reserved_id():
    rand = ParticleRandom(14)
    u = rand.population_uniform(3, Site.RESAMPLE)
    assert np.ndim(u) == 0 and 0 < u < 1
    assert u == rand.uniform([POPULATION_ID], 3, Site.RESAMPLE)[0]
    n = rand.population_integers(3, Site.NUM_STEPS, 1, 11)
    assert 1 <= n < 11
    assert rand.population_uniform(3, Site.RESAMPLE, size=(4,)).shape == (4,)


def test_sites_are_unique_and_fit_in_16_bits():
    values = [s.value for s in Site]
    assert len(set(values)) == len(values)
    assert all(0 <= v < FIRST_USER_SITE for v in values)


def test_generator_is_keyed():
    rand = ParticleRandom(15)
    a = rand.generator(Site.INIT, 3).normal(size=4)
    np.testing.assert_array_equal(a, ParticleRandom(15).generator(Site.INIT, 3).normal(size=4))
    assert not np.array_equal(a, rand.generator(Site.INIT, 4).normal(size=4))


@pytest.mark.parametrize(
    ("call", "error"),
    [
        (lambda r: r.uniform([-1], 0, Site.ACCEPT), ValueError),
        (lambda r: r.uniform([2**32], 0, Site.ACCEPT), ValueError),
        (lambda r: r.uniform([0.5], 0, Site.ACCEPT), TypeError),
        (lambda r: r.uniform(np.zeros((2, 2), int), 0, Site.ACCEPT), ValueError),
        (lambda r: r.uniform([0], -1, Site.ACCEPT), ValueError),
        (lambda r: r.uniform([0], 0, 2**16), ValueError),
        (lambda r: r.uniform([0], 0, Site.ACCEPT, sub=2**16), ValueError),
        (lambda r: r.integers([0], 0, Site.ACCEPT, 3, 3), ValueError),
        (lambda r: r.integers([0], 0, Site.ACCEPT, 0, 2**32 + 1), ValueError),
    ],
)
def test_invalid_arguments(call, error):
    with pytest.raises(error):
        call(ParticleRandom(0))


@pytest.mark.parametrize("seed", [-1, 2**64, 1.5, True])
def test_invalid_seed(seed):
    with pytest.raises((ValueError, TypeError)):
        ParticleRandom(seed)


def test_empty_batch():
    rand = ParticleRandom(0)
    assert rand.normal(np.array([], dtype=int), 0, Site.MOMENTUM, size=(3,)).shape == (0, 3)


def _reference_words(rand, ids, k, site, sub, step, num_words):
    """The words from the NumPy reference Philox, with the counter layout written out."""
    ids = np.asarray(ids, dtype=np.uint64)
    blocks = -(-num_words // 4)
    counter = np.empty((len(ids), blocks, 4), dtype=np.uint64)
    counter[:, :, 0] = ids[:, None]
    counter[:, :, 1] = k
    counter[:, :, 2] = ((np.uint64(site) << np.uint64(16)) | np.asarray(sub, np.uint64))[:, None]
    counter[:, :, 3] = (np.asarray(step, np.uint64) << np.uint64(16))[:, None] | np.arange(
        blocks, dtype=np.uint64
    )
    out = philox4x32(counter.reshape(-1, 4), (rand.seed & 0xFFFFFFFF, rand.seed >> 32))
    return out.reshape(len(ids), -1)[:, :num_words]


@pytest.mark.parametrize("num_words", [1, 2, 3, 4, 5, 8, 13])
def test_compiled_kernels_match_the_numpy_reference(num_words):
    rand = ParticleRandom(2**64 - 12345)
    gen = np.random.default_rng(0)
    ids = gen.integers(0, 2**32, size=50)
    sub = gen.integers(0, 2**16, size=50)
    step = gen.integers(0, 2**16, size=50)
    expected = _reference_words(rand, ids, 2**32 - 7, Site.NUTS_SELECT, sub, step, num_words)
    words = rand.words(ids, 2**32 - 7, Site.NUTS_SELECT, sub, num_words, step)
    np.testing.assert_array_equal(words, expected)

    # Uniforms are built from consecutive word pairs, high word first
    count = num_words // 2
    if count:
        w = expected[:, : 2 * count].astype(np.uint64)
        r = ((w[:, 0::2] << np.uint64(32)) | w[:, 1::2]) >> np.uint64(11)
        u = rand.uniform(ids, 2**32 - 7, Site.NUTS_SELECT, sub, (count,), step)
        np.testing.assert_array_equal(u, (r.astype(np.float64) + 0.5) * 2.0**-53)
