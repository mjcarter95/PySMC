"""Distinct particles: how many particles are not copies of another.

Resampling replaces particles by copies of their ancestors, and a move that is rejected leaves a
copy where it was. The weights don't show this: straight after resampling every weight is 1/N
and the ESS is N, even if every particle is a copy of one. Counting the distinct positions does.

Each position is reduced to a 64-bit key, so under MPI only one key per particle (and, for
:func:`distinct_ess`, one weight) is gathered, and copies on different processes are counted
once. Only exact copies are found: a copy that a move shifted by a tiny amount counts as
distinct.
"""

import warnings

import numpy as np

from pysmc.executor.base import gather_all

#: Default ``distinct_threshold``: a run whose final particles are less than this fraction
#: distinct is flagged with a warning.
DISTINCT_FRACTION_WARNING = 0.25


def check_distinct_threshold(threshold):
    """Validate a ``distinct_threshold``: a fraction in [0, 1]."""
    if isinstance(threshold, bool) or not 0.0 <= threshold <= 1.0:
        raise ValueError(
            f"distinct_threshold must be in [0, 1], got {threshold!r}; it is the fraction of "
            "distinct final particles below which the run is flagged (0 never flags)."
        )
    return float(threshold)


def _mix64(x):
    """The splitmix64 finaliser: a bijection on uint64 whose every output bit depends on every
    input bit. Arithmetic wraps modulo 2^64."""
    x = x ^ (x >> np.uint64(30))
    x = x * np.uint64(0xBF58476D1CE4E5B9)
    x = x ^ (x >> np.uint64(27))
    x = x * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def row_keys(positions):
    """A 64-bit hash of each row's 8-byte words: equal rows get equal keys.

    Two different rows share a key with probability about 2^-64, which would count them as one.
    """
    # Adding 0.0 turns -0.0 into 0.0, so the two zeros hash alike.
    rows = np.ascontiguousarray(np.asarray(positions, dtype=np.float64) + 0.0)
    words = rows.reshape(len(rows), -1).view(np.uint64)
    keys = np.full(len(rows), np.uint64(0x9E3779B97F4A7C15))
    for column in words.T:
        keys = _mix64(keys ^ column)
    return keys


def num_distinct(positions, executor):
    """Number of distinct positions over all processes; every process gets the same value."""
    return int(np.unique(gather_all(row_keys(positions), executor)).size)


def distinct_ess(positions, normalised_weights, executor):
    """ESS of the weights, and the ESS counting copies of the same particle once.

    Merging the copies, so that each distinct position carries the total weight of its copies,
    gives (sum W)^2 / sum_g (sum_{i in g} W_i)^2, which is at most the number of distinct
    particles.

    Returns:
        ``(ess, ess_distinct, num_distinct)`` over all processes.
    """
    keys = gather_all(row_keys(positions), executor)
    weights = gather_all(np.asarray(normalised_weights, dtype=float), executor)
    _, groups = np.unique(keys, return_inverse=True)
    group_weights = np.bincount(np.ravel(groups), weights=weights)
    total = np.sum(weights)
    ess = total**2 / np.sum(weights**2)
    ess_distinct = total**2 / np.sum(group_weights**2)
    return float(ess), float(ess_distinct), int(np.count_nonzero(group_weights > 0))


def warn_if_few_distinct(stats, executor, threshold=DISTINCT_FRACTION_WARNING, stacklevel=3):
    """Warn on rank 0 if fewer than ``threshold`` of the run's final particles are distinct.

    As with ``resampling_threshold``, 0 never warns and 1 warns whenever any copies remain.
    Nothing is checked if the run didn't record ``num_distinct``.
    """
    counts = getattr(stats, "num_distinct", None)
    if counts is None or len(counts) == 0 or np.isnan(counts[-1]) or executor.rank != 0:
        return
    fraction = counts[-1] / stats.N
    if fraction < threshold:
        warnings.warn(
            f"Only {int(counts[-1])} of the {stats.N} final particles ({fraction:.0%}) are "
            f"distinct, below distinct_threshold = {threshold:g}; the rest are copies left by "
            "resampling that the moves did not spread out. The ESS does not show this, and the "
            "estimates rest on fewer particles than it suggests. Check stats.acceptance_rate: "
            "tune the step size or metric, or use more moves. See stats.num_distinct for every "
            "iteration.",
            UserWarning,
            stacklevel=stacklevel,
        )
