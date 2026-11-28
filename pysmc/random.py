"""Keyed, counter-based random numbers, so a run doesn't depend on how particles are split.

Every random number in a run is a pure function of ``(seed, particle, iteration, site, sub)``:

- ``particle`` is the particle's global index (its slot across all processes);
- ``iteration`` is the SMC iteration ``k``;
- ``site`` names the place in the code that draws (a :class:`Site`);
- ``sub`` separates repeated draws at one site within an iteration (the move repetition, the
  NUTS tree depth, ...).

The numbers come from the Philox4x32-10 generator (Salmon, Moraes, Dror and Shaw, "Parallel
random numbers: as easy as 1, 2, 3", SC 2011), which turns a 128-bit counter and a 64-bit key
into 128 random bits. The key is the seed, and the counter is
``(particle, iteration, site << 16 | sub, block)``, where ``block`` numbers the 128-bit blocks
of one draw. No generator state is stored: a particle gets the same numbers whatever the other
particles in the batch are, and whichever process holds it, which is what makes a run's result
independent of the number of processes.
"""

from enum import IntEnum, unique

import numpy as np
from scipy.special import ndtr, ndtri

__all__ = [
    "POPULATION_ID",
    "ParticleRandom",
    "Site",
    "philox4x32",
]

_MASK32 = np.uint64(0xFFFFFFFF)
_SHIFT32 = np.uint64(32)
_PHILOX_M0 = np.uint64(0xD2511F53)
_PHILOX_M1 = np.uint64(0xCD9E8D57)
_PHILOX_W0 = np.uint64(0x9E3779B9)
_PHILOX_W1 = np.uint64(0xBB67AE85)

#: Particle id reserved for population draws: one value shared by every particle.
POPULATION_ID = 0xFFFFFFFF

_MAX_SUB = 1 << 16


def philox4x32(counter, key, rounds=10):
    """The Philox4x32 bijection: random 32-bit words from counters and a key.

    Args:
        counter: ``(n, 4)`` array of 32-bit counter words (any unsigned or non-negative integer
            dtype; values must be below 2**32).
        key: Two 32-bit key words.
        rounds: Number of rounds; 10 is the standard Philox4x32-10.

    Returns:
        ``(n, 4)`` ``uint32`` array: the generator's output for each counter.
    """
    c = np.asarray(counter, dtype=np.uint64)
    if c.ndim != 2 or c.shape[1] != 4:
        raise ValueError(f"counter must have shape (n, 4), got {c.shape}.")
    c0, c1, c2, c3 = (c[:, i] & _MASK32 for i in range(4))
    k0, k1 = (np.uint64(int(w) & 0xFFFFFFFF) for w in key)
    for r in range(rounds):
        if r:
            k0 = (k0 + _PHILOX_W0) & _MASK32
            k1 = (k1 + _PHILOX_W1) & _MASK32
        p0 = c0 * _PHILOX_M0  # exact: both factors are below 2**32
        p1 = c2 * _PHILOX_M1
        hi0, lo0 = p0 >> _SHIFT32, p0 & _MASK32
        hi1, lo1 = p1 >> _SHIFT32, p1 & _MASK32
        c0, c1, c2, c3 = hi1 ^ c1 ^ k0, lo1, hi0 ^ c3 ^ k1, lo0
    return np.stack([c0, c1, c2, c3], axis=1).astype(np.uint32)


@unique
class Site(IntEnum):
    """The places in PySMC that draw random numbers.

    Each draw site has its own id, so draws at different sites never share a counter. Add a
    member for every new site; ``@unique`` rejects a repeated id. Ids must be below 2**16.
    """

    INIT = 1
    RESAMPLE = 2
    ACCEPT = 3
    RW_STEP = 10
    MOMENTUM = 20
    STEP_JITTER = 21
    NUM_STEPS = 22
    NUTS_SLICE = 30
    NUTS_DIRECTION = 31
    NUTS_SELECT = 32
    FT_INIT_STEP = 40
    FT_INIT_NUM_STEPS = 41
    FT_POOL = 42
    FT_STEP_PERTURB = 43
    FT_NUM_STEPS_PERTURB = 44
    PRETUNE_STEP = 50
    PRETUNE_NUM_STEPS = 51
    PRETUNE_POOL = 52
    WARMUP_MOMENTUM = 60
    LKERNEL_FIT = 70


def _as_ids(ids):
    ids = np.asarray(ids)
    if ids.ndim != 1:
        raise ValueError(f"ids must be a 1-D array of particle ids, got shape {ids.shape}.")
    if ids.size and not np.issubdtype(ids.dtype, np.integer):
        raise TypeError(f"ids must be integers, got dtype {ids.dtype}.")
    ids = ids.astype(np.int64)
    if ids.size and (ids.min() < 0 or ids.max() > POPULATION_ID):
        raise ValueError(f"Particle ids must be in [0, {POPULATION_ID}].")
    return ids.astype(np.uint64)


def _check_word(value, name, limit=1 << 32):
    value = int(value)
    if not 0 <= value < limit:
        raise ValueError(f"{name} must be an integer in [0, {limit}), got {value}.")
    return value


class ParticleRandom:
    """Random numbers keyed by particle, iteration and draw site.

    Every method takes ``ids`` (a 1-D array of global particle ids), the iteration ``k``, the
    draw ``site`` and ``sub``, and returns one draw of shape ``size`` per id, as an array of
    shape ``(len(ids), *size)``. A draw depends only on its own key: the same id, ``k``, site and
    ``sub`` give the same value whatever the other ids in the call, so subsets of the particles
    (e.g. NUTS's active trajectories) can draw independently. ``sub`` may be a scalar or one
    value per id. Different sites, ``sub``, ``k`` or ids give independent streams.

    The ``population_*`` methods draw values shared by every particle (e.g. a resampling offset)
    under the reserved id :data:`POPULATION_ID`; every process computes the same value, so
    nothing needs broadcasting.

    Args:
        seed: Non-negative integer below 2**64, the generator's key. None draws one from OS
            entropy (available afterwards as ``seed``).
    """

    def __init__(self, seed=None):
        if seed is None:
            seed = int(np.random.SeedSequence().entropy) & ((1 << 64) - 1)
        if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
            raise TypeError(f"seed must be a non-negative integer, got {seed!r}.")
        self.seed = _check_word(seed, "seed", 1 << 64)
        self._key = (self.seed & 0xFFFFFFFF, self.seed >> 32)

    def __repr__(self):
        return f"ParticleRandom(seed={self.seed})"

    # ------------------------------------------------------------------ raw bits

    def words(self, ids, k, site, sub=0, num_words=4):
        """``num_words`` random 32-bit words per id, as a ``(len(ids), num_words)`` uint32 array."""
        ids = _as_ids(ids)
        k = _check_word(k, "k")
        site = _check_word(site, "site", _MAX_SUB)
        sub = np.broadcast_to(np.asarray(sub, dtype=np.int64), ids.shape)
        if sub.size and (sub.min() < 0 or sub.max() >= _MAX_SUB):
            raise ValueError(f"sub must be in [0, {_MAX_SUB}).")
        num_words = int(num_words)
        num_blocks = -(-num_words // 4)
        n = ids.size
        counter = np.empty((n, num_blocks, 4), dtype=np.uint64)
        counter[:, :, 0] = ids[:, None]
        counter[:, :, 1] = k
        counter[:, :, 2] = ((site << 16) | sub.astype(np.uint64))[:, None]
        counter[:, :, 3] = np.arange(num_blocks, dtype=np.uint64)
        out = philox4x32(counter.reshape(-1, 4), self._key)
        return out.reshape(n, num_blocks * 4)[:, :num_words]

    def _uint64(self, ids, k, site, sub, size):
        """One 64-bit word per value: ``(len(ids), *size)`` uint64."""
        size = _size(size)
        count = int(np.prod(size, dtype=np.int64))
        w = self.words(ids, k, site, sub, 2 * count).astype(np.uint64)
        r = (w[:, 0::2] << _SHIFT32) | w[:, 1::2]
        return r.reshape(len(r), *size)

    # ------------------------------------------------------------------ transforms

    def uniform(self, ids, k, site, sub=0, size=()):
        """Uniform draws in the open interval (0, 1), with 53 random bits each."""
        r = self._uint64(ids, k, site, sub, size) >> np.uint64(11)
        return (r.astype(np.float64) + 0.5) * 2.0**-53

    def normal(self, ids, k, site, sub=0, size=()):
        """Standard normal draws, by the inverse normal CDF of :meth:`uniform`."""
        return ndtri(self.uniform(ids, k, site, sub, size))

    def exponential(self, ids, k, site, sub=0, size=()):
        """Exponential draws with rate 1, as ``-log(u)``."""
        return -np.log(self.uniform(ids, k, site, sub, size))

    def integers(self, ids, k, site, low, high, sub=0, size=()):
        """Integers in ``[low, high)``, by multiply-shift of a 64-bit word.

        ``high - low`` must be in [1, 2**32]. The probabilities differ from uniform by less
        than ``(high - low) * 2**-64``.
        """
        low, high = int(low), int(high)
        span = high - low
        if not 1 <= span <= 1 << 32:
            raise ValueError(f"high - low must be in [1, 2**32], got {span}.")
        r = self._uint64(ids, k, site, sub, size)
        n = np.uint64(span)
        # floor(r * n / 2**64) without overflow: r = hi * 2**32 + lo, and n <= 2**32.
        hi, lo = r >> _SHIFT32, r & _MASK32
        value = (hi * n + ((lo * n) >> _SHIFT32)) >> _SHIFT32
        return value.astype(np.int64) + low

    def truncated_normal(self, ids, k, site, loc, scale, lower, sub=0):
        """Normal(loc, scale) draws truncated to ``[lower, inf)``, one per id.

        ``loc``, ``scale`` and ``lower`` are scalars or one value per id. The draw is by the
        inverse CDF of the upper tail, which stays accurate when ``lower`` is many standard
        deviations above ``loc``.
        """
        u = self.uniform(ids, k, site, sub)
        loc, scale, lower = (
            np.broadcast_to(np.asarray(v, float), u.shape) for v in (loc, scale, lower)
        )
        a = (lower - loc) / scale
        z = -ndtri((1.0 - u) * ndtr(-a))
        return loc + scale * np.maximum(z, a)

    # ------------------------------------------------------------------ population draws

    def population_uniform(self, k, site, sub=0, size=()):
        """Uniform draws in (0, 1) shared by every particle and every process."""
        return self.uniform([POPULATION_ID], k, site, sub, size)[0]

    def population_integers(self, k, site, low, high, sub=0, size=()):
        """Integers in ``[low, high)`` shared by every particle and every process."""
        return self.integers([POPULATION_ID], k, site, low, high, sub, size)[0]

    # ------------------------------------------------------------------ non-vectorised draws

    def generator(self, site, *key):
        """A NumPy Generator keyed by ``(seed, site, *key)``, for draws that can't be vectorised.

        For example, the initial particles come from a distribution's ``rvs(size,
        random_state)``; drawing particle i's from ``generator(Site.INIT, i)`` keeps them
        independent of how the particles are split across processes.
        """
        spawn_key = (int(site), *(int(v) for v in key))
        return np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=spawn_key))


def _size(size):
    """``size`` as a shape tuple: None or () for one value, an int, or a tuple."""
    if size is None:
        return ()
    if isinstance(size, (int, np.integer)):
        return (int(size),)
    return tuple(int(s) for s in size)
