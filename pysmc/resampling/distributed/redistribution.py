"""Fixed-size redistribution (Varsi, Maskell & Spirakis 2021), ported from SMCComponents.

Given each process's block of ``n`` particles and their numbers of copies (which sum to
``N = n P`` over the ``P`` processes), redistribution leaves every process with exactly ``n``
particles: the copies, in global order. Copies of particle i fill the slots before those of
particle i + 1, so slot j holds the ancestor that sequential ``np.repeat`` gives slot j.

It runs in two phases of O(log N) point-to-point exchanges each:

1. **Rotational nearly-sort** (Algorithm 2 of the paper): particles with copies move left,
   past the particles with none, so the copied particles are contiguous from slot 0.
2. **Rotational split** (Algorithm 4): each copied particle moves right to the slot where its
   copies start (its exclusive prefix sum of copies), and copies that spill past a process's
   block are split off and sent on.

Each process then expands its particles with ``np.repeat``. ``N`` and ``P`` must be powers of
two. The particles are rows of an integer matrix (see :func:`pysmc.resampling.base.pack`), so
the masking below (multiplying by 0 or 1 and adding) moves them bit for bit.

Changes from SMCComponents: the communicator is passed in rather than ``MPI.COMM_WORLD``, the
copies are ``int64``, and unused code is dropped.
"""

from math import log2

import numpy as np


def inclusive_prefix_sum(comm, values):
    """Cumulative sum of ``values`` over the particles of every process, in rank order."""
    csum = np.cumsum(values)
    offset = comm.exscan(int(csum[-1]) if len(csum) else 0)
    return csum + (offset or 0)


def _column(mask):
    return np.asarray(mask)[:, np.newaxis]


def _rotate(comm, ncopies, x, starter, send_partner, recv_partner):
    """Send this process's (ncopies, x, starter) to one partner and receive another's."""
    ncopies_recv = np.empty_like(ncopies)
    x_recv = np.empty_like(x)
    comm.Sendrecv(ncopies, dest=send_partner, sendtag=0, recvbuf=ncopies_recv, source=recv_partner)
    comm.Sendrecv(x, dest=send_partner, sendtag=1, recvbuf=x_recv, source=recv_partner)
    starter_recv = comm.sendrecv(int(starter), dest=send_partner, source=recv_partner, sendtag=2)
    return ncopies_recv, x_recv, starter_recv


def _accept(x, ncopies, x_recv, ncopies_recv, keep):
    """Keep this process's rows where ``keep`` is true and add the received ones, which fill
    only the rows left empty."""
    return x * _column(keep) + x_recv, keep * ncopies + ncopies_recv


# ---------------------------------------------------------------------------- nearly-sort


def _sequential_nearly_sort(x, ncopies):
    """Move the particles with copies to the front of the block; return the number of others."""
    copied = ncopies > 0
    count = int(np.sum(copied))
    x_new, ncopies_new = np.zeros_like(x), np.zeros_like(ncopies)
    x_new[:count] = x[copied]
    ncopies_new[:count] = ncopies[copied]
    return x_new, ncopies_new, len(ncopies) - count


def _nearly_sort_divide_and_rotate(x, ncopies, shifts, and_bit):
    """Split the block for the first, within-block shift: the first ``r`` rows go left."""
    loc_n = len(ncopies)
    r = shifts & and_bit
    first = np.arange(loc_n) < r
    starter = shifts - (shifts & and_bit)
    ncopies_to_send = np.roll(first * ncopies, -r)
    ncopies_to_keep = np.roll(~first * ncopies, -r)
    x_to_send = np.roll(x * _column(first), -r, axis=0)
    x_to_keep = np.roll(x * _column(~first), -r, axis=0)
    return ncopies_to_send, x_to_send, starter, ncopies_to_keep, x_to_keep, starter


def _nearly_sort_divide(ncopies, x, shifts, and_bit):
    """Send the whole block if bit ``and_bit`` of its shift is set, else keep it."""
    lsb = (shifts >> int(log2(and_bit))) & 1
    starter_to_send = shifts - (shifts & and_bit)
    starter_to_keep = (1 - lsb) * shifts
    ncopies_to_send = lsb * ncopies
    ncopies_to_keep = (1 - lsb) * ncopies
    x_to_send = x * _column(ncopies_to_send > 0)
    x_to_keep = x * _column(ncopies_to_keep > 0)
    return ncopies_to_send, x_to_send, starter_to_send, ncopies_to_keep, x_to_keep, starter_to_keep


def rotational_nearly_sort(comm, x, ncopies):
    """Phase 1: the particles with copies end up contiguous from global slot 0, in order."""
    loc_n = len(ncopies)
    num_procs, rank = comm.Get_size(), comm.Get_rank()

    x, ncopies, zeros = _sequential_nearly_sort(x, ncopies)
    # Every particle with copies here moves left by the number of particles without copies on
    # the processes before this one
    shifts = comm.exscan(zeros) or 0
    max_shifts = comm.bcast(shifts, root=num_procs - 1)
    down = max(loc_n, 1)
    top = 1 if max_shifts == 0 else 1 << int(log2(max_shifts))

    if loc_n > 1:
        send_partner = (rank - 1) & (num_procs - 1)
        recv_partner = (rank + 1) & (num_procs - 1)
        lsb = (shifts & (down - 1)) > 0
        ncopies_to_send, x_to_send, starter_to_send, ncopies, x, starter = (
            _nearly_sort_divide_and_rotate(x, ncopies, shifts, down - 1)
        )
        ncopies_recv, x_recv, starter_recv = _rotate(
            comm, ncopies_to_send, x_to_send, starter_to_send, send_partner, recv_partner
        )
        x, ncopies = _accept(x, ncopies, x_recv, ncopies_recv, np.ones(loc_n, dtype=bool))
        shifts = starter_recv if lsb and recv_partner > rank else starter

    # The shift's bits from the block size up, one exchange each
    for k in 2 ** np.arange(int(log2(down)), int(log2(top)) + 1):
        dist = int(k) // loc_n
        send_partner = (rank - dist) & (num_procs - 1)
        recv_partner = (rank + dist) & (num_procs - 1)
        lsb = (shifts >> int(log2(k))) & 1
        ncopies_to_send, x_to_send, starter_to_send, ncopies, x, starter = _nearly_sort_divide(
            ncopies, x, shifts, int(k)
        )
        ncopies_recv, x_recv, starter_recv = _rotate(
            comm, ncopies_to_send, x_to_send, starter_to_send, send_partner, recv_partner
        )
        x, ncopies = _accept(x, ncopies, x_recv, ncopies_recv, np.full(loc_n, lsb == 0))
        shifts = starter_recv if lsb == 1 and recv_partner > rank else starter

    return x, ncopies


# ---------------------------------------------------------------------------- split


def _split_divide(ncopies, x, csum, starter, and_bit, base):
    """Send right by ``and_bit`` slots the copies that start at least that far ahead."""
    j = np.arange(len(ncopies))
    do_shifts = (ncopies > 0) & (csum - base - j > and_bit)
    ncopies_to_send = do_shifts * np.minimum(ncopies, np.abs(csum - base - j - and_bit))
    ncopies_to_keep = ncopies - ncopies_to_send
    x_to_send = x * _column(ncopies_to_send > 0)
    x_to_keep = x * _column(ncopies_to_keep > 0)

    sent = np.flatnonzero(do_shifts)
    pivot = sent[0] if len(sent) else 0
    starter_to_send = (csum[pivot] - ncopies_to_send[pivot]) * (ncopies_to_send[pivot] > 0)
    keep_starter = not (starter_to_send == starter and ncopies_to_send[pivot] > 0)
    starter_to_keep = starter if keep_starter else 0
    return ncopies_to_send, x_to_send, starter_to_send, ncopies_to_keep, x_to_keep, starter_to_keep


def _split_divide_and_rotate(x, ncopies, csum, rank):
    """Leaf stage: place each particle at its first slot in the block, sending the copies that
    spill past the block to the next process."""
    loc_n = len(ncopies)
    base = loc_n * rank
    j = np.arange(loc_n)

    ncopies_to_send = np.zeros_like(ncopies)
    x_to_send = np.zeros_like(x)
    x_to_keep = x

    split_and_send = (csum >= (rank + 1) * loc_n) * np.minimum(ncopies, csum - base - loc_n)
    split_and_rotate = (csum > ncopies + j + base) * (ncopies - split_and_send)
    ncopies_to_keep = ncopies - (split_and_send + split_and_rotate)

    sending = np.flatnonzero(split_and_send)
    new_index = (csum - base - split_and_send)[sending] & (loc_n - 1)
    ncopies_to_send[new_index] = split_and_send[sending]
    x_to_send[new_index] = x[sending]

    rotating = np.flatnonzero(split_and_rotate)
    new_index = (csum - ncopies - base)[rotating]
    ncopies_to_keep[new_index] = split_and_rotate[rotating]
    x_to_keep[new_index] = x[rotating]

    return ncopies_to_send, x_to_send, ncopies_to_keep, x_to_keep


def rotational_split(comm, x, ncopies):
    """Phase 2: each particle's copies move to their slots; spills are split off and sent on."""
    loc_n = len(ncopies)
    num_procs, rank = comm.Get_size(), comm.Get_rank()
    base = rank * loc_n

    csum = inclusive_prefix_sum(comm, ncopies) * (ncopies > 0)
    starter = csum[0] - ncopies[0]

    down = max(loc_n, 1)
    max_bit = int(np.max((ncopies > 0) * (csum - np.arange(loc_n) - base)))
    top = comm.allreduce(max_bit, op=_max_op(comm))
    top = top >> 1 if (top & -top) == top else 1 << int(log2(top))  # the highest bit to move
    top = max(top, 1)

    for k in 2 ** np.arange(int(log2(top)), int(log2(down)) - 1, -1):
        dist = int(k) // loc_n
        send_partner = (rank + dist) & (num_procs - 1)
        recv_partner = (rank - dist) & (num_procs - 1)
        ncopies_to_send, x_to_send, starter_to_send, ncopies, x, starter = _split_divide(
            ncopies, x, csum, starter, int(k), base
        )
        ncopies_recv, x_recv, starter_recv = _rotate(
            comm, ncopies_to_send, x_to_send, starter_to_send, send_partner, recv_partner
        )
        x, ncopies = _accept(x, ncopies, x_recv, ncopies_recv, ncopies > 0)
        starter = starter_recv if (starter_recv > 0 and rank > recv_partner) else starter
        csum = starter + np.cumsum(ncopies)

    if loc_n > 1:
        send_partner = (rank + 1) & (num_procs - 1)
        recv_partner = (rank - 1) & (num_procs - 1)
        ncopies_to_send, x_to_send, ncopies, x = _split_divide_and_rotate(x, ncopies, csum, rank)
        ncopies_recv, x_recv, _ = _rotate(
            comm, ncopies_to_send, x_to_send, 0, send_partner, recv_partner
        )
        x, ncopies = _accept(x, ncopies, x_recv, ncopies_recv, ncopies > 0)

    return x, ncopies


def _max_op(comm):
    from mpi4py import MPI

    return MPI.MAX


def fixed_size_redistribution(comm, x, ncopies):
    """This process's ``len(x)`` rows after resampling: the copies, in global order.

    Args:
        comm: The MPI communicator.
        x: This process's particles, one row each, as an integer matrix.
        ncopies: Number of copies of each of this process's particles (``int64``); they sum to
            ``len(x)`` times the number of processes over all processes.
    """
    x = np.ascontiguousarray(x)
    ncopies = np.ascontiguousarray(ncopies, dtype=np.int64)
    if comm.Get_size() > 1:
        x, ncopies = rotational_nearly_sort(comm, x, ncopies)
        x, ncopies = rotational_split(comm, x, ncopies)
    return np.repeat(x, ncopies, axis=0)
