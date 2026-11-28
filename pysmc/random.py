"""Keyed, counter-based random numbers, so a run doesn't depend on how particles are split.

Every random number in a run is a pure function of ``(seed, particle, k, site, sub, step)``:

- ``particle`` is the particle's global index (its slot across all processes);
- ``k`` numbers the draw event: each collective call that draws (a move, a resampling, ...)
  is the next event, in the same order on every process;
- ``site`` names the place in the code that draws (a :class:`Site`);
- ``sub`` and ``step`` separate repeated draws at one site within an event (the NUTS tree depth
  and leaf, the warm-up's doubling iteration, ...).

The numbers come from the Philox4x32-10 generator (Salmon, Moraes, Dror and Shaw, "Parallel
random numbers: as easy as 1, 2, 3", SC 2011), which turns a 128-bit counter and a 64-bit key
into 128 random bits. The key is the seed, and the counter is
``(particle, k, site << 16 | sub, step << 16 | block)``, where ``block`` numbers the 128-bit
blocks of one draw. The only state is the event counter ``k``: a particle gets the same numbers
whatever the other particles in the batch are, and whichever process holds it, which is what
makes a run's result independent of the number of processes.
"""

from enum import IntEnum, unique

import numpy as np
from scipy.special import ndtr, ndtri

from pysmc._philox_kernels import philox_uint64, philox_uniform, philox_words

__all__ = [
    "POPULATION_ID",
    "Draws",
    "FIRST_USER_SITE",
    "ParticleRandom",
    "Site",
    "as_particle_random",
    "philox4x32",
]

_MASK32 = np.uint64(0xFFFFFFFF)
_SHIFT32 = np.uint64(32)

#: Particle id reserved for population draws: one value shared by every particle.
POPULATION_ID = 0xFFFFFFFF

_MAX_SUB = 1 << 16

#: The first draw-site id free for components outside PySMC: ids from here to 2**16 - 1 are
#: never used by a :class:`Site`.
FIRST_USER_SITE = 1 << 10


def _round_keys(key, rounds):
    """The (rounds, 2, 1) Philox round keys: the key bumped by the Weyl constants each round."""
    k0, k1 = (int(w) & 0xFFFFFFFF for w in key)
    out = np.empty((rounds, 2, 1), dtype=np.uint64)
    for r in range(rounds):
        out[r, 0, 0] = (k0 + r * 0x9E3779B9) & 0xFFFFFFFF
        out[r, 1, 0] = (k1 + r * 0xBB67AE85) & 0xFFFFFFFF
    return out


_MULTIPLIERS = np.array([[0xD2511F53], [0xCD9E8D57]], dtype=np.uint64)


def philox4x32(counter, key, rounds=10, round_keys=None):
    """The Philox4x32 bijection: random 32-bit words from counters and a key.

    Args:
        counter: ``(n, 4)`` array of 32-bit counter words (any unsigned or non-negative integer
            dtype; values must be below 2**32).
        key: Two 32-bit key words.
        rounds: Number of rounds; 10 is the standard Philox4x32-10.
        round_keys: The precomputed round keys of ``key`` (an optimisation).

    Returns:
        ``(n, 4)`` ``uint32`` array: the generator's output for each counter.
    """
    c = np.asarray(counter, dtype=np.uint64)
    if c.ndim != 2 or c.shape[1] != 4:
        raise ValueError(f"counter must have shape (n, 4), got {c.shape}.")
    if round_keys is None:
        round_keys = _round_keys(key, rounds)
    # Rows (c0, c2), which are multiplied, and (c1, c3). A round maps
    # (c0, c1, c2, c3) -> (hi(M1 c2) ^ c1 ^ k0, lo(M1 c2), hi(M0 c0) ^ c3 ^ k1, lo(M0 c0)).
    a = np.ascontiguousarray(c[:, 0::2].T) & _MASK32
    b = np.ascontiguousarray(c[:, 1::2].T) & _MASK32
    for r in range(rounds):
        p = a * _MULTIPLIERS  # exact: both factors are below 2**32
        a = (p >> _SHIFT32)[::-1] ^ b ^ round_keys[r]
        b = (p & _MASK32)[::-1]
    out = np.empty((c.shape[0], 4), dtype=np.uint32)
    out[:, 0::2] = a.T
    out[:, 1::2] = b.T
    return out


@unique
class Site(IntEnum):
    """The places in PySMC that draw random numbers.

    Each draw site has its own id, so draws at different sites never share a counter. Add a
    member for every new site; ``@unique`` rejects a repeated id. Ids must be below 2**16.
    Components outside PySMC use ids from :data:`FIRST_USER_SITE` up.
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
    return np.ascontiguousarray(ids, dtype=np.uint64)


def _check_word(value, name, limit=1 << 32):
    value = int(value)
    if not 0 <= value < limit:
        raise ValueError(f"{name} must be an integer in [0, {limit}), got {value}.")
    return value


class ParticleRandom:
    """Random numbers keyed by particle, draw event and draw site.

    Every method takes ``ids`` (a 1-D array of global particle ids), the draw event ``k``, the
    draw ``site``, and ``sub`` and ``step``, and returns one draw of shape ``size`` per id, as an
    array of shape ``(len(ids), *size)``. A draw depends only on its own key: the same id,
    ``k``, site, ``sub`` and ``step`` give the same value whatever the other ids in the call, so
    subsets of the particles (e.g. NUTS's active trajectories) can draw independently. ``sub``
    and ``step`` may be scalars or one value per id, each below 2**16. Different keys give
    independent streams.

    **Draw events.** ``k`` numbers the collective calls that draw: :meth:`draws` (or
    :meth:`advance`) moves to the next event and returns a :class:`Draws` bound to it. Every
    process makes the same sequence of these calls (one per move, resampling, ...), so ``k`` is
    the same on every process. Within one event, repeated draws at one site are told apart by
    ``sub`` and ``step`` (e.g. the NUTS tree depth and leaf), which must depend only on the
    particle's own history, never on the batch or the process.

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
        self._k0, self._k1 = (np.uint64(w) for w in self._key)
        self.event = -1

    def __repr__(self):
        return f"ParticleRandom(seed={self.seed}, event={self.event})"

    # ------------------------------------------------------------------ draw events

    def advance(self):
        """Move to the next draw event, and return its number ``k``."""
        self.event += 1
        _check_word(self.event, "draw event")
        return self.event

    def draws(self, ids):
        """Move to the next draw event, and return a :class:`Draws` for ``ids`` at it."""
        return Draws(self, ids, self.advance())

    # ------------------------------------------------------------------ checked entry points

    def _checked(self, ids, k, site):
        return _as_ids(ids), np.uint64(_check_word(k, "k")), _check_site(site)

    def words(self, ids, k, site, sub=0, num_words=4, step=0):
        """``num_words`` random 32-bit words per id, as a ``(len(ids), num_words)`` uint32 array.

        The counter of block ``b`` of particle ``i``'s words is
        ``(ids[i], k, site << 16 | sub, step << 16 | b)``.
        """
        uids, k, site = self._checked(ids, k, site)
        num_words = int(num_words)
        if -(-num_words // 4) > _MAX_SUB:
            raise ValueError(f"At most {4 * _MAX_SUB} words per draw, got {num_words}.")
        sub, step = _key_words(sub, step, uids.size)
        return philox_words(uids, k, site, sub, step, num_words, self._k0, self._k1)

    def uniform(self, ids, k, site, sub=0, size=(), step=0):
        """Uniform draws in the open interval (0, 1), with 53 random bits each."""
        return self._uniform(*self._checked(ids, k, site), sub, size, step)

    def normal(self, ids, k, site, sub=0, size=(), step=0):
        """Standard normal draws, by the inverse normal CDF of :meth:`uniform`."""
        return ndtri(self.uniform(ids, k, site, sub, size, step))

    def exponential(self, ids, k, site, sub=0, size=(), step=0):
        """Exponential draws with rate 1, as ``-log(u)``."""
        return -np.log(self.uniform(ids, k, site, sub, size, step))

    def integers(self, ids, k, site, low, high, sub=0, size=(), step=0):
        """Integers in ``[low, high)``, by multiply-shift of a 64-bit word.

        ``low`` and ``high`` are integers, or arrays that broadcast against the result (e.g.
        one bound per id, with a trailing axis for ``size``). ``high - low`` must be in
        [1, 2**32]. The probabilities differ from uniform by less than
        ``(high - low) * 2**-64``.
        """
        return self._integers(*self._checked(ids, k, site), low, high, sub, size, step)

    # ------------------------------------------------------------------ unchecked core

    def _uniform(self, uids, k, site, sub, size, step):
        """:meth:`uniform` for ids already checked (a uint64 array), ``k`` and ``site``."""
        size = _size(size)
        count = _count(size)
        sub, step = _key_words(sub, step, uids.size)
        out = philox_uniform(uids, k, site, sub, step, count, self._k0, self._k1)
        return out.reshape(uids.size, *size)

    def _exponential(self, uids, k, site, sub, size, step):
        return -np.log(self._uniform(uids, k, site, sub, size, step))

    def _integers(self, uids, k, site, low, high, sub, size, step):
        size = _size(size)
        sub, step = _key_words(sub, step, uids.size)
        r = philox_uint64(uids, k, site, sub, step, _count(size), self._k0, self._k1)
        r = r.reshape(uids.size, *size)
        low = np.asarray(low, dtype=np.int64)
        span = np.asarray(high, dtype=np.int64) - low
        if span.size and (span.min() < 1 or span.max() > 1 << 32):
            raise ValueError("high - low must be in [1, 2**32].")
        n = np.broadcast_to(span.astype(np.uint64), r.shape)
        # floor(r * n / 2**64) without overflow: r = hi * 2**32 + lo, and n <= 2**32.
        hi, lo = r >> _SHIFT32, r & _MASK32
        value = (hi * n + ((lo * n) >> _SHIFT32)) >> _SHIFT32
        return value.astype(np.int64) + low

    def truncated_normal(self, ids, k, site, loc, scale, lower, sub=0, step=0):
        """Normal(loc, scale) draws truncated to ``[lower, inf)``, one per id.

        ``loc``, ``scale`` and ``lower`` are scalars or one value per id. The draw is by the
        inverse CDF of the upper tail, which stays accurate when ``lower`` is many standard
        deviations above ``loc``.
        """
        u = self.uniform(ids, k, site, sub, (), step)
        loc, scale, lower = (
            np.broadcast_to(np.asarray(v, float), u.shape) for v in (loc, scale, lower)
        )
        a = (lower - loc) / scale
        z = -ndtri((1.0 - u) * ndtr(-a))
        return loc + scale * np.maximum(z, a)

    # ------------------------------------------------------------------ population draws

    def population_uniform(self, k, site, sub=0, size=(), step=0):
        """Uniform draws in (0, 1) shared by every particle and every process."""
        return self.uniform([POPULATION_ID], k, site, sub, size, step)[0]

    def population_integers(self, k, site, low, high, sub=0, size=(), step=0):
        """Integers in ``[low, high)`` shared by every particle and every process."""
        return self.integers([POPULATION_ID], k, site, low, high, sub, size, step)[0]

    # ------------------------------------------------------------------ non-vectorised draws

    def generator(self, site, *key):
        """A NumPy Generator keyed by ``(seed, site, *key)``, for draws that can't be vectorised.

        For example, the initial particles come from a distribution's ``rvs(size,
        random_state)``; drawing particle i's from ``generator(Site.INIT, i)`` keeps them
        independent of how the particles are split across processes.
        """
        spawn_key = (int(site), *(int(v) for v in key))
        return np.random.default_rng(np.random.SeedSequence(self.seed, spawn_key=spawn_key))


class Draws:
    """The draws of one event for a set of particles: :class:`ParticleRandom` with ``ids`` and
    ``k`` bound, and optionally default ``sub`` and ``step``.

    ``draws[index]`` is the same event for a subset of the particles (any NumPy index of
    ``ids``), whose draws equal the corresponding rows of the full set's. ``draws.at(sub=...,
    step=...)`` sets the defaults, so code that draws at one site needn't know the depth or
    step it is called at. Methods take the ``site`` first, then the remaining arguments of the
    :class:`ParticleRandom` method.

    The ids and ``k`` are checked once, when the Draws is made; each draw then checks only its
    site, ``sub`` and ``step``.
    """

    def __init__(self, rand, ids, k, sub=0, step=0, *, _uids=None):
        self.rand = rand
        self._uids = _as_ids(ids) if _uids is None else _uids
        self.k = _check_word(k, "k")
        self._k = np.uint64(self.k)
        self.sub = sub
        self.step = step

    @property
    def ids(self):
        """The particles' global ids."""
        return self._uids.astype(np.int64)

    def __len__(self):
        return len(self._uids)

    def __getitem__(self, index):
        if not isinstance(index, slice):
            index = np.asarray(index)
        sub, step = (v[index] if np.ndim(v) else v for v in (self.sub, self.step))
        return Draws(self.rand, None, self.k, sub, step, _uids=self._uids[index])

    def at(self, sub=None, step=None):
        """The same draws with default ``sub`` and ``step`` (the current ones where None)."""
        return Draws(
            self.rand,
            None,
            self.k,
            self.sub if sub is None else sub,
            self.step if step is None else step,
            _uids=self._uids,
        )

    def __repr__(self):
        return f"Draws(k={self.k}, {len(self)} particles, sub={self.sub}, step={self.step})"

    def _key(self, sub, step):
        return (self.sub if sub is None else sub), (self.step if step is None else step)

    def uniform(self, site, sub=None, size=(), step=None):
        sub, step = self._key(sub, step)
        return self.rand._uniform(self._uids, self._k, _check_site(site), sub, size, step)

    def normal(self, site, sub=None, size=(), step=None):
        return ndtri(self.uniform(site, sub, size, step))

    def exponential(self, site, sub=None, size=(), step=None):
        sub, step = self._key(sub, step)
        return self.rand._exponential(self._uids, self._k, _check_site(site), sub, size, step)

    def integers(self, site, low, high, sub=None, size=(), step=None):
        sub, step = self._key(sub, step)
        return self.rand._integers(
            self._uids, self._k, _check_site(site), low, high, sub, size, step
        )

    def truncated_normal(self, site, loc, scale, lower, sub=None, step=None):
        sub, step = self._key(sub, step)
        return self.rand.truncated_normal(self.ids, self.k, site, loc, scale, lower, sub, step)

    def population_uniform(self, site, sub=0, size=(), step=0):
        return self.rand.population_uniform(self.k, site, sub, size, step)

    def population_integers(self, site, low, high, sub=0, size=(), step=0):
        return self.rand.population_integers(self.k, site, low, high, sub, size, step)


def as_particle_random(rng):
    """Return ``rng`` as a :class:`ParticleRandom`.

    A ParticleRandom is returned as it is; an integer seeds a new one; a NumPy Generator seeds
    one from a 64-bit draw (so code that passes ``np.random.default_rng(seed)`` stays
    reproducible); None gives an unseeded one.
    """
    if isinstance(rng, ParticleRandom):
        return rng
    if rng is None:
        return ParticleRandom()
    if isinstance(rng, np.random.Generator):
        return ParticleRandom(int(rng.integers(0, 2**63)))
    return ParticleRandom(rng)


def _check_site(site):
    """``site`` as a uint64, after checking it fits its 16 bits (else streams could collide)."""
    if not 0 <= site < _MAX_SUB:
        raise ValueError(f"site must be an integer in [0, {_MAX_SUB}), got {site}.")
    return np.uint64(int(site))


def _key_words(sub, step, n):
    """``sub`` and ``step`` as uint64 arrays of length ``n``, after checking they fit 16 bits.

    Out-of-range values would spill into the neighbouring counter bits, so two different draws
    could share a stream: these checks are never skipped.
    """
    return _key_word(sub, n, "sub"), _key_word(step, n, "step")


def _key_word(value, n, name):
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        if not 0 <= value < _MAX_SUB:
            raise ValueError(f"{name} must be in [0, {_MAX_SUB}), got {value}.")
        return np.full(n, value, dtype=np.uint64)
    return np.ascontiguousarray(_per_id(value, (n,), name))


def _count(size):
    count = int(np.prod(size, dtype=np.int64))
    if -(-count // 2) > _MAX_SUB:
        raise ValueError(f"At most {2 * _MAX_SUB} values per particle in one draw, got {count}.")
    return count


def _per_id(value, shape, name):
    value = np.asarray(value)
    if value.size and not np.issubdtype(value.dtype, np.integer):
        raise TypeError(f"{name} must be integers, got dtype {value.dtype}.")
    value = np.broadcast_to(value.astype(np.int64), shape)
    if value.size and (value.min() < 0 or value.max() >= _MAX_SUB):
        raise ValueError(f"{name} must be in [0, {_MAX_SUB}).")
    return value.astype(np.uint64)


def _size(size):
    """``size`` as a shape tuple: None or () for one value, an int, or a tuple."""
    if size is None:
        return ()
    if isinstance(size, (int, np.integer)):
        return (int(size),)
    return tuple(int(s) for s in size)
