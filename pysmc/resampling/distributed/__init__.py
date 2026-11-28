"""Redistribution of resampled particles across MPI processes.

Ported from SMCComponents (https://github.com/UoL-SignalProcessingGroup/SMCComponents, by
Alessandro Varsi), which implements the O(log N) redistribution of

    A. Varsi, S. Maskell and P. G. Spirakis, "An O(log2 N) fully-balanced resampling algorithm
    for particle filters on distributed memory architectures", Algorithms 14(12), 342, 2021.
"""

from .redistribution import fixed_size_redistribution, inclusive_prefix_sum

__all__ = ["fixed_size_redistribution", "inclusive_prefix_sum"]
