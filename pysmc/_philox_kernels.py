"""Compiled Philox4x32-10 kernels for :mod:`pysmc.random`.

They give the same bits as the NumPy reference :func:`pysmc.random.philox4x32` (the tests check
this), with the counters built and the output transformed inside one compiled loop, so a draw
costs one call with no NumPy temporaries. Every value is held in a ``uint64`` and every constant
is a ``uint64``, so no operation promotes to a float.

The counter of block ``b`` of particle ``i`` is ``(ids[i], k, site << 16 | sub[i],
step[i] << 16 | b)``; value ``v`` of a particle is built from words ``2v`` and ``2v + 1`` of its
blocks, as ``word[2v] << 32 | word[2v + 1]``.
"""

import numpy as np
from numba import njit

_M0 = np.uint64(0xD2511F53)
_M1 = np.uint64(0xCD9E8D57)
_W0 = np.uint64(0x9E3779B9)
_W1 = np.uint64(0xBB67AE85)
_MASK = np.uint64(0xFFFFFFFF)
_S11 = np.uint64(11)
_S16 = np.uint64(16)
_S32 = np.uint64(32)
_2_M53 = 2.0**-53


@njit(cache=True, inline="always")
def _block(c0, c1, c2, c3, k0, k1):
    for _ in range(10):
        p0 = c0 * _M0  # exact: both factors are below 2**32
        p1 = c2 * _M1
        c0, c1, c2, c3 = (p1 >> _S32) ^ c1 ^ k0, p1 & _MASK, (p0 >> _S32) ^ c3 ^ k1, p0 & _MASK
        k0 = (k0 + _W0) & _MASK
        k1 = (k1 + _W1) & _MASK
    return c0, c1, c2, c3


@njit(cache=True)
def philox_words(ids, k, site, sub, step, num_words, k0, k1):
    """``(len(ids), num_words)`` uint32 words."""
    n = ids.shape[0]
    out = np.empty((n, num_words), dtype=np.uint32)
    word2 = site << _S16
    for i in range(n):
        c2 = word2 | sub[i]
        c3 = step[i] << _S16
        for j in range(0, num_words, 4):
            o0, o1, o2, o3 = _block(ids[i], k, c2, c3 | np.uint64(j // 4), k0, k1)
            out[i, j] = o0
            if j + 1 < num_words:
                out[i, j + 1] = o1
            if j + 2 < num_words:
                out[i, j + 2] = o2
            if j + 3 < num_words:
                out[i, j + 3] = o3
    return out


@njit(cache=True)
def philox_uint64(ids, k, site, sub, step, count, k0, k1):
    """``(len(ids), count)`` uint64 values."""
    n = ids.shape[0]
    out = np.empty((n, count), dtype=np.uint64)
    word2 = site << _S16
    for i in range(n):
        c2 = word2 | sub[i]
        c3 = step[i] << _S16
        for v in range(0, count, 2):
            o0, o1, o2, o3 = _block(ids[i], k, c2, c3 | np.uint64(v // 2), k0, k1)
            out[i, v] = (o0 << _S32) | o1
            if v + 1 < count:
                out[i, v + 1] = (o2 << _S32) | o3
    return out


@njit(cache=True)
def philox_uniform(ids, k, site, sub, step, count, k0, k1):
    """``(len(ids), count)`` uniforms in (0, 1): the top 53 bits of each value, plus a half."""
    n = ids.shape[0]
    out = np.empty((n, count), dtype=np.float64)
    word2 = site << _S16
    for i in range(n):
        c2 = word2 | sub[i]
        c3 = step[i] << _S16
        for v in range(0, count, 2):
            o0, o1, o2, o3 = _block(ids[i], k, c2, c3 | np.uint64(v // 2), k0, k1)
            out[i, v] = (np.float64(((o0 << _S32) | o1) >> _S11) + 0.5) * _2_M53
            if v + 1 < count:
                out[i, v + 1] = (np.float64(((o2 << _S32) | o3) >> _S11) + 0.5) * _2_M53
    return out
